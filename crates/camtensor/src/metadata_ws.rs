//! Lightweight in-process WebSocket server for the metadata channel, for
//! applications that do not run `camtensor serve`.
//!
//! Endpoints (same paths as the service):
//! * `/v1/metadata` (or `/`): every stream; `?streams=a,b` filters.
//! * `/v1/streams/{id}/metadata`: one stream.
//!
//! With a token, clients send `Authorization: Bearer <token>` or, from a
//! browser (which cannot set headers on WebSockets), `?access_token=<token>`.
//! Without a token, upgrades from web pages of other origins and requests
//! with a `Host` name other than `localhost` (DNS rebinding) are refused.
//! The handshake must complete within 10 s, and at most 256 clients are
//! served at once.

use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::http::StatusCode;
use tokio_tungstenite::tungstenite::{Message, Utf8Bytes};

use camtensor_core::auth::{
    bearer_token, check_unauthenticated_request, query_param, token_matches, validate_token,
};
use camtensor_core::{Error, Result};

use crate::metadata::MetadataHub;

/// Options of [`crate::Engine::serve_metadata`].
#[derive(Debug, Clone, Default)]
pub struct MetadataServerOptions {
    /// Bearer token clients must present (header or `access_token` query).
    pub token: Option<String>,
    /// Allow a non-loopback address without a token.
    pub insecure: bool,
}

/// Which streams a metadata subscription wants, from the request path and
/// query. `None` for an unknown path.
pub fn parse_route(path: &str, query: Option<&str>) -> Option<Option<Vec<String>>> {
    let p = path.trim_end_matches('/');
    if p.is_empty() || p == "/v1/metadata" {
        let streams = query
            .and_then(|q| query_param(q, "streams").or_else(|| query_param(q, "stream")))
            .map(|s| s.split(',').filter(|x| !x.is_empty()).map(str::to_string).collect());
        return Some(streams);
    }
    let id = p.strip_prefix("/v1/streams/")?.strip_suffix("/metadata")?;
    let id = camtensor_core::auth::percent_decode(id);
    (!id.is_empty()).then(|| Some(vec![id]))
}

/// Refuses a non-loopback bind without a token unless `insecure`.
///
/// `what` names the server and what an anonymous client could do with it;
/// `hint` says how to set a token or opt out (option names differ between
/// the CLI, the YAML configuration and the APIs).
pub fn check_exposure(
    addrs: &[SocketAddr],
    token: bool,
    insecure: bool,
    what: &str,
    hint: &str,
) -> Result<()> {
    let public: Vec<String> =
        addrs.iter().filter(|a| !a.ip().is_loopback()).map(ToString::to_string).collect();
    if !public.is_empty() && !token && !insecure {
        return Err(Error::config(format!(
            "refusing to listen on {} without a token: {what}. {hint}",
            public.join(", ")
        )));
    }
    Ok(())
}

const METADATA_EXPOSURE: &str = "anyone who can reach the metadata WebSocket server could read \
    what your model sees on every camera";
const METADATA_HINT: &str = "Set a token (metadata.token / token_file, or the `token` option), \
    bind to 127.0.0.1, or set `insecure` to accept the risk";
/// Time a client has to complete the WebSocket handshake.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Most concurrent clients.
const MAX_CLIENTS: usize = 256;

pub(crate) fn start(
    rt: &tokio::runtime::Handle,
    hub: Arc<MetadataHub>,
    listen: &str,
    opts: MetadataServerOptions,
) -> Result<(SocketAddr, tokio::task::AbortHandle)> {
    if let Some(t) = &opts.token {
        validate_token(t)?;
    }
    let addrs: Vec<SocketAddr> = listen
        .to_socket_addrs()
        .map_err(|e| Error::config(format!("metadata listen address '{listen}': {e}")))?
        .collect();
    check_exposure(&addrs, opts.token.is_some(), opts.insecure, METADATA_EXPOSURE, METADATA_HINT)?;
    let std_listener = std::net::TcpListener::bind(&addrs[..])?;
    std_listener.set_nonblocking(true)?;
    let local = std_listener.local_addr()?;
    let listener = {
        let _g = rt.enter();
        TcpListener::from_std(std_listener)?
    };
    let token: Option<Arc<str>> = opts.token.map(Arc::from);
    tracing::info!("metadata WebSocket server on ws://{local}/v1/metadata");
    let task = rt.spawn(async move {
        let slots = Arc::new(tokio::sync::Semaphore::new(MAX_CLIENTS));
        loop {
            match listener.accept().await {
                Ok((sock, peer)) => {
                    let Ok(permit) = slots.clone().try_acquire_owned() else {
                        tracing::warn!(%peer, "metadata server: {MAX_CLIENTS} clients already; closing");
                        continue;
                    };
                    let (hub, token) = (hub.clone(), token.clone());
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Err(e) = connection(sock, hub, token).await {
                            tracing::debug!(%peer, "metadata client ended: {e}");
                        }
                    });
                }
                Err(e) => {
                    tracing::warn!("metadata server accept failed: {e}");
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
            }
        }
    });
    Ok((local, task.abort_handle()))
}

fn reject(code: StatusCode, msg: &str) -> ErrorResponse {
    let mut r = ErrorResponse::new(Some(format!("{{\"error\":\"{msg}\"}}")));
    *r.status_mut() = code;
    if code == StatusCode::UNAUTHORIZED {
        r.headers_mut().insert(
            "WWW-Authenticate",
            "Bearer realm=\"camtensor\"".parse().expect("static header"),
        );
    }
    r
}

/// Checks the bearer token of a WebSocket upgrade (header or
/// `access_token` query parameter).
pub(crate) fn authorized(req: &Request, token: Option<&str>) -> bool {
    let Some(expected) = token else {
        let h = |n| req.headers().get(n).and_then(|v| v.to_str().ok());
        return check_unauthenticated_request(h("host"), h("origin")).is_ok();
    };
    let header = req
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(bearer_token)
        .map(str::to_string);
    let given = header.or_else(|| req.uri().query().and_then(|q| query_param(q, "access_token")));
    token_matches(expected, given.as_deref())
}

// The handshake callback signature (large `ErrorResponse`) is fixed by tungstenite.
#[allow(clippy::result_large_err)]
async fn connection(
    sock: TcpStream,
    hub: Arc<MetadataHub>,
    token: Option<Arc<str>>,
) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    sock.set_nodelay(true)?;
    let mut route: Option<Option<Vec<String>>> = None;
    let handshake = tokio_tungstenite::accept_hdr_async(sock, |req: &Request, resp: Response| {
        if !authorized(req, token.as_deref()) {
            return Err(if token.is_some() {
                reject(StatusCode::UNAUTHORIZED, "unauthorized")
            } else {
                reject(StatusCode::FORBIDDEN, "cross-origin or non-local request without a token")
            });
        }
        match parse_route(req.uri().path(), req.uri().query()) {
            Some(r) => {
                route = Some(r);
                Ok(resp)
            }
            None => Err(reject(StatusCode::NOT_FOUND, "not found")),
        }
    });
    let ws = tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake)
        .await
        .map_err(|_| "WebSocket handshake timed out")??;
    let streams = route.unwrap_or(None);
    let rt = tokio::runtime::Handle::current();
    let mut rx = hub.subscribe(streams, rt);
    let (mut sink, mut source) = ws.split();
    loop {
        tokio::select! {
            m = rx.recv() => match m {
                Ok(p) => sink.send(Message::Text(Utf8Bytes::from(&*p.json))).await?,
                Err(_) => {
                    let _ = sink.send(Message::Close(None)).await;
                    return Ok(());
                }
            },
            incoming = source.next() => match incoming {
                None | Some(Err(_)) | Some(Ok(Message::Close(_))) => return Ok(()),
                // Pings are answered by tungstenite; other client messages are ignored.
                Some(Ok(_)) => {}
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes() {
        assert_eq!(parse_route("/v1/metadata", None), Some(None));
        assert_eq!(parse_route("/", None), Some(None));
        assert_eq!(
            parse_route("/v1/metadata", Some("streams=a,b&access_token=x")),
            Some(Some(vec!["a".into(), "b".into()]))
        );
        assert_eq!(
            parse_route("/v1/streams/site1%2Fcam/metadata", None),
            Some(Some(vec!["site1/cam".into()]))
        );
        assert_eq!(parse_route("/v1/streams//metadata", None), None);
        assert_eq!(parse_route("/nope", None), None);
    }

    #[test]
    fn exposure() {
        let lo: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let any: SocketAddr = "0.0.0.0:1".parse().unwrap();
        assert!(check_exposure(&[lo], false, false, "x", "y").is_ok());
        assert!(check_exposure(&[any], false, false, "x", "y").is_err());
        assert!(check_exposure(&[any], true, false, "x", "y").is_ok());
        assert!(check_exposure(&[any], false, true, "x", "y").is_ok());
    }
}
