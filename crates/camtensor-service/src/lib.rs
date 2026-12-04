//! Standalone camtensor service.
//!
//! * **Control plane** (HTTP/JSON, default `127.0.0.1:7070`, optional
//!   HTTPS/mTLS): manage streams and outputs, read statistics and Prometheus
//!   metrics, stream published metadata over WebSocket.
//! * **Data plane** (TCP, default `127.0.0.1:7071`, plus an optional Unix
//!   socket): clients subscribe to an output and receive batches through a
//!   ring of slots in host shared memory or, with `memory: cuda`, in GPU
//!   memory shared through CUDA VMM handles (see `camtensor-client`), and
//!   may publish their model's results back.
//!
//! | Method | Path | Description |
//! |---|---|---|
//! | GET | `/health` | Liveness probe (no token unless `protect_health`) |
//! | GET | `/v1/info` | Version, device, capabilities |
//! | GET | `/v1/stats` | Engine statistics (JSON) |
//! | GET | `/metrics` | Prometheus metrics (token unless `public_metrics`) |
//! | GET | `/v1/config` | Current configuration (credentials redacted) |
//! | GET | `/v1/streams` | Stream statistics |
//! | POST | `/v1/streams` | Add a stream (`StreamConfig` JSON) |
//! | GET | `/v1/streams/{id}` | One stream |
//! | DELETE | `/v1/streams/{id}` | Remove a stream |
//! | POST | `/v1/streams/{id}/force_active` | `{"seconds": 10}` bypasses gating |
//! | POST | `/v1/streams/{id}/clips` | Record an event clip: `{"pre": 5, "post": 10, "reason": "door"}` (all optional) |
//! | GET | `/v1/clips` | Finished clip files (MP4 and JSON sidecars), newest first |
//! | GET | `/v1/clips/{name}` | Download a clip file (`Range` supported) |
//! | GET | `/v1/outputs` | Output configurations |
//! | POST | `/v1/outputs/{name}` | Add an output (`OutputConfig` JSON) |
//! | GET | `/v1/discover?timeout=3` | ONVIF WS-Discovery (devices only) |
//! | POST | `/v1/discover` | `{"timeout": 3, "user": "...", "password": "..."}`: devices with profiles and stream URIs |
//! | GET (WebSocket) | `/v1/metadata` | Published metadata of every stream (`?streams=a,b`) |
//! | GET (WebSocket) | `/v1/streams/{id}/metadata` | Published metadata of one stream |
//!
//! With a token, every request needs `Authorization: Bearer <token>`;
//! WebSocket upgrades may pass `?access_token=<token>` instead (browsers
//! cannot set headers on WebSockets). Without a token, requests from web
//! pages are refused (an `Origin` that is neither loopback nor the service
//! itself), and so are requests whose `Host` is a name other than
//! `localhost` (DNS rebinding); use an IP address or set a token.
//! Credentials in camera URLs are redacted from every response, error and
//! log line.

#![warn(missing_docs)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;

use camtensor::core::auth::{
    bearer_token, check_unauthenticated_request, query_param, token_matches, validate_token,
};
use camtensor::core::redact::{redact_json, redact_text};
use camtensor::{Engine, Error, MetadataReceiver, OutputConfig, StreamConfig};

mod dataplane;
mod gpu;
#[cfg(feature = "tls")]
mod tls;

/// Authentication of the control and data planes.
#[derive(Clone, Default)]
pub struct AuthOptions {
    /// Bearer token; `None` disables authentication (loopback only unless
    /// `ServeOptions::insecure`).
    pub token: Option<String>,
    /// Require the token for `/health` too (default: open, for probes).
    pub protect_health: bool,
    /// Serve `/metrics` without the token (default: protected).
    pub public_metrics: bool,
}

impl std::fmt::Debug for AuthOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthOptions")
            .field("token", &self.token.as_ref().map(|_| "***"))
            .field("protect_health", &self.protect_health)
            .field("public_metrics", &self.public_metrics)
            .finish()
    }
}

/// HTTPS for the control plane.
#[derive(Debug, Clone)]
pub struct TlsOptions {
    /// Certificate chain (PEM).
    pub cert: PathBuf,
    /// Private key (PEM: PKCS#8, PKCS#1 or SEC1).
    pub key: PathBuf,
    /// Require client certificates signed by this CA (PEM): mutual TLS.
    pub client_ca: Option<PathBuf>,
}

/// Service options.
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// Control plane address.
    pub http: SocketAddr,
    /// Data plane address.
    pub data: SocketAddr,
    /// Additional data plane endpoint on a Unix domain socket (Unix only;
    /// created with mode 0600). On Linux, GPU-memory subscriptions receive
    /// their CUDA handles over it (`SCM_RIGHTS`).
    pub data_unix: Option<PathBuf>,
    /// Directory for shared-memory files (default: `/dev/shm` on Linux,
    /// the temp dir elsewhere).
    pub shm_dir: PathBuf,
    /// Token and public endpoints.
    pub auth: AuthOptions,
    /// HTTPS for the control plane (`tls` feature).
    pub tls: Option<TlsOptions>,
    /// Allow non-loopback addresses without a token.
    pub insecure: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            http: "127.0.0.1:7070".parse().expect("addr"),
            data: "127.0.0.1:7071".parse().expect("addr"),
            data_unix: None,
            shm_dir: default_shm_dir(),
            auth: AuthOptions::default(),
            tls: None,
            insecure: false,
        }
    }
}

/// Default shared-memory directory.
pub fn default_shm_dir() -> PathBuf {
    let shm = PathBuf::from("/dev/shm");
    if cfg!(target_os = "linux") && shm.is_dir() { shm } else { std::env::temp_dir() }
}

/// Checks the options before binding: a valid token, and no non-loopback
/// address without a token unless `insecure`. The error explains why.
pub fn check_options(opts: &ServeOptions) -> std::io::Result<()> {
    let invalid = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, m);
    if let Some(t) = &opts.auth.token {
        validate_token(t).map_err(|e| invalid(e.to_string()))?;
    }
    camtensor::metadata_ws::check_exposure(
        &[opts.http, opts.data],
        opts.auth.token.is_some(),
        opts.insecure,
        "anyone who can reach the service could add or remove cameras, read the \
         configuration, receive frames and read or publish detection metadata",
        "Set a token (--token-file or CAMTENSOR_TOKEN), bind to 127.0.0.1, or pass --insecure \
         to accept the risk",
    )
    .map_err(|e| invalid(e.to_string().replace("invalid configuration: ", "")))?;
    if opts.data_unix.is_some() && !cfg!(unix) {
        return Err(invalid("a Unix-socket data plane needs a Unix system".into()));
    }
    if opts.tls.is_some() && !cfg!(feature = "tls") {
        return Err(invalid("TLS requested but camtensor-service was built without `tls`".into()));
    }
    Ok(())
}

/// Runs the control and data planes until `shutdown` resolves.
pub async fn serve(
    engine: Engine,
    opts: ServeOptions,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    check_options(&opts)?;
    if opts.auth.token.is_none() {
        tracing::warn!("no token configured: the service accepts any local client");
    }
    let http = TcpListener::bind(opts.http).await?;
    let data = TcpListener::bind(opts.data).await?;
    let token: Option<Arc<str>> = opts.auth.token.as_deref().map(Arc::from);
    #[cfg(unix)]
    let unix_task = match &opts.data_unix {
        Some(path) => {
            let listener = bind_unix(path)?;
            tracing::info!("data plane on unix:{}", path.display());
            let (e, dir, t) = (engine.clone(), opts.shm_dir.clone(), token.clone());
            Some((tokio::spawn(dataplane::unix(e, listener, dir, t)), UnixPath(path.clone())))
        }
        None => None,
    };
    let data_task = tokio::spawn(dataplane::tcp(engine.clone(), data, opts.shm_dir.clone(), token));
    let app = router_with_auth(engine, opts.auth.clone());
    let res = match &opts.tls {
        None => {
            tracing::info!("control plane on http://{}", http.local_addr()?);
            tracing::info!("data plane on tcp://{}", opts.data);
            axum::serve(http, app).with_graceful_shutdown(shutdown).await
        }
        #[cfg(feature = "tls")]
        Some(t) => {
            let acceptor = tls::acceptor(t)?;
            tracing::info!(
                mtls = t.client_ca.is_some(),
                "control plane on https://{}",
                http.local_addr()?
            );
            tracing::info!("data plane on tcp://{}", opts.data);
            let listener = tls::TlsListener::new(http, acceptor);
            axum::serve(listener, app).with_graceful_shutdown(shutdown).await
        }
        #[cfg(not(feature = "tls"))]
        Some(_) => unreachable!("checked by check_options"),
    };
    data_task.abort();
    #[cfg(unix)]
    if let Some((t, _path)) = unix_task {
        t.abort();
    }
    res
}

/// Removes the Unix socket file when the service stops.
#[cfg(unix)]
struct UnixPath(PathBuf);

#[cfg(unix)]
impl Drop for UnixPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Binds the Unix-socket data plane (owner-only permissions). A stale
/// socket file left by a previous run is replaced; any other file is not.
#[cfg(unix)]
fn bind_unix(path: &std::path::Path) -> std::io::Result<tokio::net::UnixListener> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    if let Ok(m) = std::fs::symlink_metadata(path) {
        if !m.file_type().is_socket() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("{} exists and is not a socket", path.display()),
            ));
        }
        std::fs::remove_file(path)?;
    }
    let l = tokio::net::UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(l)
}

/// Builds the HTTP router without authentication (for embedding behind
/// your own auth layer, and tests). See [`router_with_auth`].
pub fn router(engine: Engine) -> Router {
    router_with_auth(engine, AuthOptions::default())
}

/// Builds the HTTP router with bearer-token authentication.
pub fn router_with_auth(engine: Engine, auth: AuthOptions) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/info", get(info))
        .route("/v1/stats", get(stats))
        .route("/metrics", get(metrics))
        .route("/v1/config", get(config))
        .route("/v1/streams", get(list_streams).post(add_stream))
        .route("/v1/streams/{id}", get(get_stream).delete(delete_stream))
        .route("/v1/streams/{id}/force_active", post(force_active))
        .route("/v1/streams/{id}/clips", post(record_clip))
        .route("/v1/clips", get(list_clips))
        .route("/v1/clips/{name}", get(get_clip))
        .route("/v1/streams/{id}/metadata", get(ws_stream))
        .route("/v1/metadata", get(ws_all))
        .route("/v1/outputs", get(list_outputs))
        .route("/v1/outputs/{name}", post(add_output))
        .route("/v1/discover", get(discover_get).post(discover_post))
        .layer(axum::middleware::from_fn_with_state(Arc::new(auth), require_token))
        .with_state(engine)
}

/// [`check_unauthenticated_request`] on the `Host` (or URI authority) and
/// `Origin` of `req`.
fn check_browser_request(req: &Request) -> Result<(), &'static str> {
    let h = |n: header::HeaderName| req.headers().get(n).and_then(|v| v.to_str().ok());
    let host = h(header::HOST).or_else(|| req.uri().authority().map(|a| a.as_str()));
    check_unauthenticated_request(host, h(header::ORIGIN))
}

async fn require_token(State(auth): State<Arc<AuthOptions>>, req: Request, next: Next) -> Response {
    let Some(expected) = auth.token.as_deref() else {
        // No token: only non-browser clients and local pages (see the
        // crate docs).
        if let Err(why) = check_browser_request(&req) {
            tracing::debug!(path = %req.uri().path(), "rejected request: {why}");
            return (StatusCode::FORBIDDEN, Json(serde_json::json!({ "error": why })))
                .into_response();
        }
        return next.run(req).await;
    };
    let path = req.uri().path();
    if (path == "/health" && !auth.protect_health) || (path == "/metrics" && auth.public_metrics) {
        return next.run(req).await;
    }
    let header = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(bearer_token)
        .map(str::to_string);
    // Browsers cannot set headers on WebSockets: accept the token in the
    // query string for upgrade requests only.
    let is_upgrade = req
        .headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    let given = header.or_else(|| {
        is_upgrade.then(|| req.uri().query().and_then(|q| query_param(q, "access_token"))).flatten()
    });
    if token_matches(expected, given.as_deref()) {
        return next.run(req).await;
    }
    tracing::debug!(%path, "rejected request without a valid token");
    let mut r = (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "error": "unauthorized" })))
        .into_response();
    r.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer realm=\"camtensor\""));
    r
}

struct ApiError(Error);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let code = match &self.0 {
            Error::Config(_) => StatusCode::BAD_REQUEST,
            Error::NotFound(_) => StatusCode::NOT_FOUND,
            Error::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        let msg = redact_text(&self.0.to_string());
        (code, Json(serde_json::json!({ "error": msg }))).into_response()
    }
}

impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        Self(e)
    }
}

impl From<JsonRejection> for ApiError {
    fn from(e: JsonRejection) -> Self {
        // serde messages may quote the rejected input (URLs with
        // credentials): IntoResponse redacts them.
        Self(Error::Config(e.body_text()))
    }
}

type ApiResult<T> = Result<T, ApiError>;

/// Serialises `v` and redacts credentials (URLs, passwords, tokens).
fn redacted<T: Serialize>(v: &T) -> Json<serde_json::Value> {
    let mut json = serde_json::to_value(v).unwrap_or_default();
    redact_json(&mut json);
    Json(json)
}

async fn info(State(e): State<Engine>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "name": "camtensor",
        "version": camtensor::VERSION,
        "device": e.device().to_string(),
        "devices": e.devices().iter().map(ToString::to_string).collect::<Vec<_>>(),
        "capabilities": camtensor::capabilities(),
    }))
}

async fn stats(State(e): State<Engine>) -> Json<serde_json::Value> {
    redacted(&e.stats())
}

async fn metrics(State(e): State<Engine>) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], e.stats().to_prometheus())
}

async fn config(State(e): State<Engine>) -> Json<serde_json::Value> {
    redacted(&e.config())
}

async fn list_streams(State(e): State<Engine>) -> Json<serde_json::Value> {
    redacted(&e.stats().streams)
}

async fn get_stream(
    State(e): State<Engine>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    e.stats()
        .streams
        .into_iter()
        .find(|s| s.id == id)
        .map(|s| redacted(&s))
        .ok_or_else(|| Error::NotFound(format!("stream '{id}'")).into())
}

async fn add_stream(
    State(e): State<Engine>,
    body: Result<Json<StreamConfig>, JsonRejection>,
) -> ApiResult<(StatusCode, Json<serde_json::Value>)> {
    let Json(cfg) = body?;
    let id = cfg.id.clone();
    tokio::task::spawn_blocking(move || e.add_stream(cfg))
        .await
        .map_err(|j| Error::Ingest(j.to_string()))??;
    Ok((StatusCode::CREATED, Json(serde_json::json!({ "id": id }))))
}

async fn delete_stream(State(e): State<Engine>, Path(id): Path<String>) -> ApiResult<StatusCode> {
    tokio::task::spawn_blocking(move || e.remove_stream(&id))
        .await
        .map_err(|j| Error::Ingest(j.to_string()))??;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct ForceActive {
    seconds: f64,
}

async fn force_active(
    State(e): State<Engine>,
    Path(id): Path<String>,
    body: Result<Json<ForceActive>, JsonRejection>,
) -> ApiResult<StatusCode> {
    let Json(body) = body?;
    // Negative is zero; huge values saturate (JSON has no NaN or infinity).
    let d = Duration::try_from_secs_f64(body.seconds.max(0.0)).unwrap_or(Duration::MAX);
    e.force_active(&id, d)?;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /v1/streams/{id}/clips` body (every field optional; an empty body
/// uses the stream's defaults).
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ClipRequest {
    /// Seconds before the trigger (number or `"5s"`).
    pre: Option<camtensor::core::Seconds>,
    /// Seconds after the trigger.
    post: Option<camtensor::core::Seconds>,
    /// Free-form reason stored with the clip.
    reason: Option<String>,
}

async fn record_clip(
    State(e): State<Engine>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> ApiResult<(StatusCode, Json<serde_json::Value>)> {
    let req: ClipRequest = if body.iter().all(u8::is_ascii_whitespace) {
        ClipRequest::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|err| Error::config(format!("clip request: {err}")))?
    };
    let reason = req.reason.unwrap_or_else(|| "api".into());
    let pre = req.pre.map(|s| s.duration());
    let post = req.post.map(|s| s.duration());
    let clip = tokio::task::spawn_blocking(move || e.record_clip(&id, pre, post, &reason))
        .await
        .map_err(|j| Error::Ingest(j.to_string()))??;
    let name = clip.name().to_string();
    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "name": name,
            "stream": clip.stream(),
            "file": format!("{name}.mp4"),
            "sidecar": format!("{name}.json"),
            "url": format!("/v1/clips/{name}.mp4"),
            "sidecar_url": format!("/v1/clips/{name}.json"),
        })),
    ))
}

async fn list_clips(State(e): State<Engine>) -> ApiResult<Json<Vec<camtensor::ClipFile>>> {
    let list = tokio::task::spawn_blocking(move || e.list_clips())
        .await
        .map_err(|j| Error::Ingest(j.to_string()))??;
    Ok(Json(list))
}

/// Parses a single `Range: bytes=a-b` / `a-` / `-n` against `len`;
/// `Err(())` for an unsatisfiable or unsupported range.
fn parse_range(h: &str, len: u64) -> Result<(u64, u64), ()> {
    let spec = h.trim().strip_prefix("bytes=").ok_or(())?;
    if spec.contains(',') {
        return Err(()); // multiple ranges: not supported
    }
    let (a, b) = spec.split_once('-').ok_or(())?;
    let (a, b) = (a.trim(), b.trim());
    let (start, end) = if a.is_empty() {
        let n: u64 = b.parse().map_err(|_| ())?;
        if n == 0 {
            return Err(());
        }
        (len.saturating_sub(n), len.saturating_sub(1))
    } else {
        let start: u64 = a.parse().map_err(|_| ())?;
        let end: u64 =
            if b.is_empty() { len.saturating_sub(1) } else { b.parse().map_err(|_| ())? };
        (start, end.min(len.saturating_sub(1)))
    };
    if len == 0 || start > end || start >= len {
        return Err(());
    }
    Ok((start, end))
}

async fn get_clip(
    State(e): State<Engine>,
    Path(name): Path<String>,
    headers: axum::http::HeaderMap,
) -> ApiResult<Response> {
    use tokio::io::AsyncSeekExt;
    // Validates the name and resolves it inside the clips directory only.
    let path = tokio::task::spawn_blocking(move || e.clip_file(&name))
        .await
        .map_err(|j| Error::Ingest(j.to_string()))??;
    let mut file = tokio::fs::File::open(&path).await.map_err(Error::Io)?;
    let len = file.metadata().await.map_err(Error::Io)?.len();
    let mime = if path.extension().is_some_and(|x| x == "json") {
        "application/json"
    } else {
        "video/mp4"
    };
    let range = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    let (status, start, end) = match range.map(|r| parse_range(r, len)) {
        None => (StatusCode::OK, 0, len.saturating_sub(1)),
        Some(Ok((a, b))) => (StatusCode::PARTIAL_CONTENT, a, b),
        Some(Err(())) => {
            let mut r = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
            if let Ok(v) = HeaderValue::from_str(&format!("bytes */{len}")) {
                r.headers_mut().insert(header::CONTENT_RANGE, v);
            }
            return Ok(r);
        }
    };
    let count = if len == 0 { 0 } else { end - start + 1 };
    file.seek(std::io::SeekFrom::Start(start)).await.map_err(Error::Io)?;
    let stream = futures::stream::unfold((file, count), |(mut f, left)| async move {
        if left == 0 {
            return None;
        }
        let mut buf = vec![0u8; left.min(256 * 1024) as usize];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok::<_, std::io::Error>(axum::body::Bytes::from(buf)), (f, left - n as u64)))
            }
            Err(e) => Some((Err(e), (f, 0))),
        }
    });
    let mut r = Response::new(axum::body::Body::from_stream(stream));
    *r.status_mut() = status;
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::CONTENT_LENGTH, HeaderValue::from(count));
    if status == StatusCode::PARTIAL_CONTENT
        && let Ok(v) = HeaderValue::from_str(&format!("bytes {start}-{end}/{len}"))
    {
        h.insert(header::CONTENT_RANGE, v);
    }
    Ok(r)
}

async fn list_outputs(State(e): State<Engine>) -> Json<serde_json::Value> {
    redacted(&e.config().outputs)
}

async fn add_output(
    State(e): State<Engine>,
    Path(name): Path<String>,
    body: Result<Json<OutputConfig>, JsonRejection>,
) -> ApiResult<StatusCode> {
    let Json(cfg) = body?;
    e.add_output(&name, cfg)?;
    Ok(StatusCode::CREATED)
}

/// ONVIF discovery request (`GET` query or `POST` body). Credentials are
/// only accepted in the `POST` body, never in the URL.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct DiscoverRequest {
    /// Seconds to wait for answers (default 3, at most 30).
    timeout: Option<f64>,
    user: Option<String>,
    password: Option<String>,
}

async fn discover_get(
    axum::extract::Query(q): axum::extract::Query<DiscoverRequest>,
) -> ApiResult<Json<Vec<camtensor::onvif::OnvifDevice>>> {
    if q.user.is_some() || q.password.is_some() {
        return Err(Error::config("send credentials with POST /v1/discover").into());
    }
    discover(q).await
}

async fn discover_post(
    Json(q): Json<DiscoverRequest>,
) -> ApiResult<Json<Vec<camtensor::onvif::OnvifDevice>>> {
    discover(q).await
}

async fn discover(q: DiscoverRequest) -> ApiResult<Json<Vec<camtensor::onvif::OnvifDevice>>> {
    let timeout = q.timeout.unwrap_or(3.0);
    if !timeout.is_finite() || timeout <= 0.0 || timeout > 30.0 {
        return Err(Error::config("timeout must be in (0, 30] seconds").into());
    }
    let opts = camtensor::onvif::DiscoverOptions {
        timeout: Duration::from_secs_f64(timeout),
        username: q.user,
        password: q.password,
        ..Default::default()
    };
    Ok(Json(camtensor::onvif::discover(&opts).await.map_err(Error::Io)?))
}

async fn ws_all(
    ws: WebSocketUpgrade,
    State(e): State<Engine>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let streams: Option<Vec<String>> = q
        .get("streams")
        .or_else(|| q.get("stream"))
        .map(|s| s.split(',').filter(|x| !x.is_empty()).map(str::to_string).collect());
    let refs: Option<Vec<&str>> = streams.as_ref().map(|v| v.iter().map(String::as_str).collect());
    let rx = e.subscribe_metadata(refs.as_deref());
    ws.on_upgrade(move |socket| ws_session(socket, rx))
}

async fn ws_stream(
    ws: WebSocketUpgrade,
    State(e): State<Engine>,
    Path(id): Path<String>,
) -> Response {
    let rx = e.subscribe_metadata(Some(&[id.as_str()]));
    ws.on_upgrade(move |socket| ws_session(socket, rx))
}

/// Streams messages to one WebSocket client. A slow client skips the oldest
/// messages (bounded queue); the pipeline never waits for it.
async fn ws_session(socket: WebSocket, mut rx: MetadataReceiver) {
    let (mut sink, mut source) = socket.split();
    loop {
        tokio::select! {
            m = rx.recv() => match m {
                Ok(p) => {
                    if sink.send(Message::Text(p.json.as_ref().into())).await.is_err() {
                        return;
                    }
                }
                Err(_) => {
                    let _ = sink.send(Message::Close(None)).await;
                    return;
                }
            },
            incoming = source.next() => match incoming {
                None | Some(Err(_)) | Some(Ok(Message::Close(_))) => return,
                Some(Ok(_)) => {}
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_range;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-99", 1000), Ok((0, 99)));
        assert_eq!(parse_range("bytes=900-", 1000), Ok((900, 999)));
        assert_eq!(parse_range("bytes=-100", 1000), Ok((900, 999)));
        assert_eq!(parse_range("bytes=990-2000", 1000), Ok((990, 999)));
        for bad in
            ["bytes=1000-", "bytes=5-1", "items=0-1", "bytes=0-1,5-6", "bytes=-0", "bytes=x-"]
        {
            assert!(parse_range(bad, 1000).is_err(), "{bad}");
        }
    }
}
