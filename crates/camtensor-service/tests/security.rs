//! Service security and metadata: bearer token on every endpoint (REST,
//! WebSocket, data plane), credential redaction, exposure check, TLS and
//! mutual TLS, data-plane publish. No camera needed.

use std::io::{Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use camtensor::{
    Affine2, Detection, Device, Engine, EngineConfig, FrameMeta, OutputConfig, TensorSpec,
};
use camtensor_service::{AuthOptions, ServeOptions};

const TOKEN: &str = "service-token-0123456789";

fn engine() -> Engine {
    let mut cfg = EngineConfig { device: Device::Cpu, ..Default::default() };
    cfg.outputs.insert(
        "det".into(),
        OutputConfig {
            tensor: TensorSpec { width: 32, height: 32, ..Default::default() },
            ..Default::default()
        },
    );
    Engine::new(cfg).unwrap()
}

fn http(port: u16, method: &str, path: &str, body: &str, token: Option<&str>) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let code = r.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, r)
}

fn meta(stream: &str, seq: u64) -> FrameMeta {
    FrameMeta {
        stream_id: Arc::from(stream),
        seq,
        pts: 0,
        keyframe: false,
        src_width: 64,
        src_height: 32,
        transform: Affine2::scale_translate(0.5, 1.0, 0.0, 0.0),
        capture_time_ns: None,
        rtp_timestamp: Some(42),
        recv_time_ns: 0,
        ready_time_ns: 0,
        dropped_since_last: 0,
    }
}

struct Server {
    rt: tokio::runtime::Runtime,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl Server {
    fn start(engine: &Engine, opts: ServeOptions) -> Self {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let task = rt.spawn(camtensor_service::serve(engine.clone(), opts, async {
            let _ = rx.await;
        }));
        std::thread::sleep(Duration::from_millis(300));
        Self { rt, stop: Some(tx), task: Some(task) }
    }

    fn stop(mut self) {
        let _ = self.stop.take().unwrap().send(());
        let t = self.task.take().unwrap();
        self.rt.block_on(t).unwrap().unwrap();
    }
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws(url: &str, bearer: Option<&str>) -> Result<Ws, u16> {
    let mut req = url.into_client_request().unwrap();
    if let Some(t) = bearer {
        req.headers_mut().insert("Authorization", format!("Bearer {t}").parse().unwrap());
    }
    match tokio_tungstenite::connect_async(req).await {
        Ok((s, _)) => Ok(s),
        Err(tokio_tungstenite::tungstenite::Error::Http(r)) => Err(r.status().as_u16()),
        Err(e) => panic!("{e}"),
    }
}

async fn next_json(s: &mut Ws) -> serde_json::Value {
    loop {
        let m = tokio::time::timeout(Duration::from_secs(5), s.next())
            .await
            .expect("metadata within 5 s")
            .expect("open")
            .expect("ok");
        if let Message::Text(t) = m {
            return serde_json::from_str(&t).unwrap();
        }
    }
}

const SECRETS: [&str; 4] = ["hunter2", "sekrit2", "pw-sekrit3", TOKEN];

fn assert_clean(what: &str, body: &str) {
    for s in SECRETS {
        assert!(!body.contains(s), "{what} leaks {s:?}: {body}");
    }
}

#[test]
fn token_redaction_websocket_and_data_plane() {
    let engine = engine();
    let (hp, dp) = (18680, 18681);
    let opts = ServeOptions {
        http: format!("127.0.0.1:{hp}").parse().unwrap(),
        data: format!("127.0.0.1:{dp}").parse().unwrap(),
        auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
        ..Default::default()
    };
    let server = Server::start(&engine, opts);

    // REST: /health open, everything else needs the token.
    assert_eq!(http(hp, "GET", "/health", "", None).0, 200);
    for path in ["/v1/stats", "/v1/info", "/v1/config", "/v1/streams", "/v1/outputs", "/metrics"] {
        let (code, r) = http(hp, "GET", path, "", None);
        assert_eq!(code, 401, "{path}");
        assert!(r.contains("WWW-Authenticate: Bearer") || r.contains("www-authenticate: Bearer"));
        assert_eq!(http(hp, "GET", path, "", Some("wrong-token-0123456789")).0, 401, "{path}");
        assert_eq!(http(hp, "GET", path, "", Some(TOKEN)).0, 200, "{path}");
    }
    assert_eq!(http(hp, "DELETE", "/v1/streams/x", "", None).0, 401);
    assert_eq!(http(hp, "POST", "/v1/streams", "{}", None).0, 401);
    // The query-string token is only for WebSocket upgrades.
    assert_eq!(http(hp, "GET", &format!("/v1/stats?access_token={TOKEN}"), "", None).0, 401);

    // Redaction: URL credentials, query secrets and the password field.
    let body = r#"{"id":"cam","url":"rtsp://admin:hunter2@127.0.0.1:9/live?password=sekrit2","password":"pw-sekrit3","outputs":["det"]}"#;
    let (code, r) = http(hp, "POST", "/v1/streams", body, Some(TOKEN));
    assert_eq!(code, 201, "{r}");
    let bad = r#"{"id":"bad","url":"rtsp://x/y","outputs":"rtsp://u:hunter2@h/x?pwd=sekrit2"}"#;
    let (code, r) = http(hp, "POST", "/v1/streams", bad, Some(TOKEN));
    assert_eq!(code, 400);
    assert_clean("bad request", &r);
    assert!(r.contains("***"), "{r}");
    // Wait for the failed connection to show up as last_error.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (_, r) = http(hp, "GET", "/v1/streams/cam", "", Some(TOKEN));
        if r.contains("\"last_error\":\"") || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let (_, st) = http(hp, "GET", "/v1/streams/cam", "", Some(TOKEN));
    assert!(st.contains("\"last_error\":\""), "{st}");
    assert!(st.contains("\"url\":\"rtsp://***@127.0.0.1:9/live?password=***\""), "{st}");
    for path in ["/v1/config", "/v1/streams", "/v1/streams/cam", "/v1/stats"] {
        let (code, r) = http(hp, "GET", path, "", Some(TOKEN));
        assert_eq!(code, 200);
        assert_clean(path, &r);
    }
    let (_, cfg) = http(hp, "GET", "/v1/config", "", Some(TOKEN));
    assert!(cfg.contains("rtsp://***@127.0.0.1:9/live?password=***"), "{cfg}");
    assert!(cfg.contains("\"password\":\"***\""), "{cfg}");

    server.rt.block_on(async {
        // WebSocket: token required, header or access_token query.
        let base = format!("ws://127.0.0.1:{hp}");
        assert_eq!(ws(&format!("{base}/v1/metadata"), None).await.err(), Some(401));
        assert_eq!(
            ws(&format!("{base}/v1/metadata?access_token=nope-nope-nope-nope"), None).await.err(),
            Some(401)
        );
        let mut all = ws(&format!("{base}/v1/metadata?access_token={TOKEN}"), None).await.unwrap();
        let mut cam = ws(&format!("{base}/v1/streams/cam/metadata"), Some(TOKEN)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Data plane: token required for subscribe and connect.
        let dp_addr = format!("127.0.0.1:{dp}");
        let a2 = dp_addr.clone();
        let denied = tokio::task::spawn_blocking(move || {
            let e1 = camtensor_client::Client::connect(&a2, "det").unwrap_err().to_string();
            let e2 = camtensor_client::Publisher::connect(&a2, Some("bad-token-0123456789"))
                .unwrap_err()
                .to_string();
            (e1, e2)
        })
        .await
        .unwrap();
        assert!(
            denied.0.contains("unauthorized") && denied.1.contains("unauthorized"),
            "{denied:?}"
        );

        // A separate inference process publishes results over the data plane.
        let a2 = dp_addr.clone();
        tokio::task::spawn_blocking(move || {
            let mut p = camtensor_client::Publisher::connect(&a2, Some(TOKEN)).unwrap();
            p.publish(&meta("other", 1), &[]).unwrap();
            // Box in tensor pixels: the transform halves x.
            let d = Detection::new([8.0, 8.0, 16.0, 16.0], 0.75, "car");
            p.publish(&meta("cam", 2), &[d]).unwrap();
        })
        .await
        .unwrap();
        let m = next_json(&mut all).await;
        assert_eq!(m["stream"], "other");
        let m = next_json(&mut all).await;
        let c = next_json(&mut cam).await;
        assert_eq!(m, c);
        assert_eq!((m["stream"].as_str(), m["seq"].as_u64()), (Some("cam"), Some(2)));
        assert_eq!(m["rtp_timestamp"], 42);
        assert_eq!(m["objects"][0]["box"], serde_json::json!([0.25, 0.25, 0.25, 0.25]));

        // A subscriber (shared-memory batches) can publish too.
        let a2 = dp_addr.clone();
        tokio::task::spawn_blocking(move || {
            let opts =
                camtensor_client::ClientOptions { token: Some(TOKEN.into()), ..Default::default() };
            let mut c = camtensor_client::Client::connect_with(&a2, "det", &opts).unwrap();
            assert_eq!(c.tensor.width, 32);
            c.publish(&meta("cam", 3), &[Detection::new([0.0, 0.0, 32.0, 32.0], 1.0, "all")])
                .unwrap();
        })
        .await
        .unwrap();
        let c = next_json(&mut cam).await;
        assert_eq!(c["seq"], 3);
        assert_eq!(c["objects"][0]["box"], serde_json::json!([0.0, 0.0, 1.0, 1.0]));
    });
    server.stop();
    engine.shutdown();
}

#[test]
fn public_endpoints_are_configurable() {
    let engine = engine();
    let opts = ServeOptions {
        http: "127.0.0.1:18682".parse().unwrap(),
        data: "127.0.0.1:18683".parse().unwrap(),
        auth: AuthOptions { token: Some(TOKEN.into()), protect_health: true, public_metrics: true },
        ..Default::default()
    };
    let server = Server::start(&engine, opts);
    assert_eq!(http(18682, "GET", "/health", "", None).0, 401);
    assert_eq!(http(18682, "GET", "/health", "", Some(TOKEN)).0, 200);
    let (code, r) = http(18682, "GET", "/metrics", "", None);
    assert_eq!(code, 200);
    assert!(r.contains("camtensor_metadata_published_total"));
    assert_eq!(http(18682, "GET", "/v1/stats", "", None).0, 401);
    // A huge duration must not panic the handler.
    let path = "/v1/streams/nope/force_active";
    assert_eq!(http(18682, "POST", path, r#"{"seconds":1e300}"#, Some(TOKEN)).0, 404);
    server.stop();
    engine.shutdown();
}

/// Raw request with extra headers; returns the status code.
fn http_with(port: u16, path: &str, headers: &str) -> u16 {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\n{headers}Connection: close\r\n\r\n").unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    r.split_whitespace().nth(1).unwrap().parse().unwrap()
}

/// Without a token, a web page on another origin (or reaching the service
/// through DNS rebinding) must not drive the API; with a token, the token
/// decides.
#[test]
fn no_token_refuses_browsers_of_other_sites() {
    let engine = engine();
    let (hp, dp) = (18690, 18691);
    let opts = ServeOptions {
        http: format!("127.0.0.1:{hp}").parse().unwrap(),
        data: format!("127.0.0.1:{dp}").parse().unwrap(),
        ..Default::default()
    };
    let server = Server::start(&engine, opts);
    let local = format!("Host: 127.0.0.1:{hp}\r\n");
    assert_eq!(http_with(hp, "/v1/stats", &local), 200);
    assert_eq!(http_with(hp, "/v1/stats", "Host: localhost\r\n"), 200);
    assert_eq!(
        http_with(hp, "/v1/stats", &format!("{local}Origin: http://127.0.0.1:{hp}\r\n")),
        200
    );
    assert_eq!(
        http_with(hp, "/v1/stats", &format!("{local}Origin: http://localhost:3000\r\n")),
        200
    );
    // Cross-site page and DNS rebinding.
    assert_eq!(
        http_with(hp, "/v1/stats", &format!("{local}Origin: https://evil.example\r\n")),
        403
    );
    assert_eq!(http_with(hp, "/v1/stats", &format!("{local}Origin: null\r\n")), 403);
    assert_eq!(http_with(hp, "/v1/config", "Host: evil.example:18690\r\n"), 403);
    assert_eq!(http_with(hp, "/health", "Host: rebind.evil.example\r\n"), 403);
    server.rt.block_on(async {
        let mut req = format!("ws://127.0.0.1:{hp}/v1/metadata").into_client_request().unwrap();
        req.headers_mut().insert("Origin", "https://evil.example".parse().unwrap());
        match tokio_tungstenite::connect_async(req).await {
            Err(tokio_tungstenite::tungstenite::Error::Http(r)) => {
                assert_eq!(r.status().as_u16(), 403)
            }
            other => panic!("cross-origin WebSocket accepted: {:?}", other.map(|_| ())),
        }
        assert!(ws(&format!("ws://127.0.0.1:{hp}/v1/metadata"), None).await.is_ok());
    });
    server.stop();

    // With a token, Origin and Host do not matter (the token does).
    let (hp, dp) = (18692, 18693);
    let opts = ServeOptions {
        http: format!("127.0.0.1:{hp}").parse().unwrap(),
        data: format!("127.0.0.1:{dp}").parse().unwrap(),
        auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
        ..Default::default()
    };
    let server = Server::start(&engine, opts);
    let auth = format!("Authorization: Bearer {TOKEN}\r\n");
    let h = format!("Host: cams.example\r\nOrigin: https://dashboard.example\r\n{auth}");
    assert_eq!(http_with(hp, "/v1/stats", &h), 200);
    assert_eq!(http_with(hp, "/v1/stats", "Host: cams.example\r\n"), 401);
    server.stop();
    engine.shutdown();
}

/// Data plane: a client that never sends its first message is dropped,
/// and shared-memory files get unpredictable names and private modes.
#[test]
fn data_plane_timeouts_and_private_shm_files() {
    use std::io::BufRead;
    let engine = engine();
    let (hp, dp) = (18694, 18695);
    let opts = ServeOptions {
        http: format!("127.0.0.1:{hp}").parse().unwrap(),
        data: format!("127.0.0.1:{dp}").parse().unwrap(),
        ..Default::default()
    };
    let server = Server::start(&engine, opts);

    // Silent client: closed after the first-message timeout (10 s).
    let mut idle = std::net::TcpStream::connect(("127.0.0.1", dp)).unwrap();
    idle.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let t0 = Instant::now();
    let mut buf = Vec::new();
    let _ = idle.read_to_end(&mut buf);
    let took = t0.elapsed();
    assert!(took >= Duration::from_secs(9) && took < Duration::from_secs(19), "{took:?}");

    let paths: Vec<String> = (0..2)
        .map(|_| {
            let s = std::net::TcpStream::connect(("127.0.0.1", dp)).unwrap();
            let sub = camtensor_client::protocol::ClientMsg::Subscribe {
                output: "det".into(),
                slots: 2,
                device: None,
                token: None,
                memory: camtensor_client::protocol::Memory::Host,
                pid: None,
                cuda_devices: Vec::new(),
            };
            (&s).write_all(format!("{}\n", serde_json::to_string(&sub).unwrap()).as_bytes())
                .unwrap();
            let mut line = String::new();
            std::io::BufReader::new(&s).read_line(&mut line).unwrap();
            let v: serde_json::Value = serde_json::from_str(&line).unwrap();
            let path = v["shm_path"].as_str().unwrap_or_else(|| panic!("{line}")).to_owned();
            let meta = std::fs::metadata(&path).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(meta.permissions().mode() & 0o777, 0o600, "{path}");
            }
            assert!(meta.len() > 0);
            drop(s);
            path
        })
        .collect();
    // 128 random bits in every name.
    for p in &paths {
        let stem = std::path::Path::new(p).file_stem().unwrap().to_str().unwrap();
        let rnd = stem.rsplit('-').next().unwrap();
        assert!(rnd.len() == 32 && rnd.chars().all(|c| c.is_ascii_hexdigit()), "{p}");
    }
    assert_ne!(paths[0], paths[1]);
    server.stop();
    engine.shutdown();
}

#[test]
fn refuses_public_address_without_token() {
    let mut opts = ServeOptions { http: "0.0.0.0:0".parse().unwrap(), ..Default::default() };
    let e = camtensor_service::check_options(&opts).unwrap_err().to_string();
    assert!(e.contains("without a token") && e.contains("0.0.0.0"), "{e}");
    let engine = engine();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let r = rt.block_on(camtensor_service::serve(engine.clone(), opts.clone(), async {}));
    assert!(r.is_err());
    opts.insecure = true;
    assert!(camtensor_service::check_options(&opts).is_ok());
    opts.insecure = false;
    opts.auth.token = Some(TOKEN.into());
    assert!(camtensor_service::check_options(&opts).is_ok());
    opts.auth.token = Some("short".into());
    assert!(camtensor_service::check_options(&opts).is_err());
    engine.shutdown();
}

#[cfg(feature = "tls")]
mod tls {
    use super::*;
    use rcgen::{
        BasicConstraints, CertificateParams, CertifiedIssuer, DnType, ExtendedKeyUsagePurpose,
        IsCa, KeyPair,
    };
    use rustls_pki_types::pem::PemObject;
    use rustls_pki_types::{CertificateDer, PrivateKeyDer, ServerName};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_rustls::rustls;

    struct Pki {
        dir: std::path::PathBuf,
        ca: String,
    }

    fn pki() -> Pki {
        let dir = std::env::temp_dir().join(format!("camtensor-tls-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params.distinguished_name.push(DnType::CommonName, "camtensor test CA");
        let ca = CertifiedIssuer::self_signed(ca_params, KeyPair::generate().unwrap()).unwrap();
        let leaf = |names: Vec<String>, eku: ExtendedKeyUsagePurpose, name: &str| {
            let mut p = CertificateParams::new(names).unwrap();
            p.extended_key_usages = vec![eku];
            let key = KeyPair::generate().unwrap();
            let cert = p.signed_by(&key, &ca).unwrap();
            std::fs::write(dir.join(format!("{name}.pem")), cert.pem()).unwrap();
            std::fs::write(dir.join(format!("{name}.key")), key.serialize_pem()).unwrap();
        };
        leaf(
            vec!["localhost".into(), "127.0.0.1".into()],
            ExtendedKeyUsagePurpose::ServerAuth,
            "server",
        );
        leaf(vec!["client".into()], ExtendedKeyUsagePurpose::ClientAuth, "client");
        std::fs::write(dir.join("ca.pem"), ca.pem()).unwrap();
        Pki { ca: dir.join("ca.pem").to_string_lossy().into_owned(), dir }
    }

    async fn https_get(
        port: u16,
        ca: &str,
        client: Option<(&std::path::Path, &std::path::Path)>,
        token: &str,
    ) -> std::io::Result<String> {
        let mut roots = rustls::RootCertStore::empty();
        for c in CertificateDer::pem_file_iter(ca).unwrap() {
            roots.add(c.unwrap()).unwrap();
        }
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let b = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots);
        let cfg = match client {
            Some((cert, key)) => {
                let chain: Vec<_> =
                    CertificateDer::pem_file_iter(cert).unwrap().map(|c| c.unwrap()).collect();
                b.with_client_auth_cert(chain, PrivateKeyDer::from_pem_file(key).unwrap()).unwrap()
            }
            None => b.with_no_client_auth(),
        };
        let conn = tokio_rustls::TlsConnector::from(Arc::new(cfg));
        let tcp = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        let mut s = conn.connect(ServerName::try_from("localhost").unwrap(), tcp).await?;
        let req = format!(
            "GET /v1/info HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes()).await?;
        let mut out = String::new();
        s.read_to_string(&mut out).await?;
        Ok(out)
    }

    #[test]
    fn https_and_mutual_tls() {
        let p = pki();
        let engine = engine();
        let tls = camtensor_service::TlsOptions {
            cert: p.dir.join("server.pem"),
            key: p.dir.join("server.key"),
            client_ca: None,
        };
        let opts = ServeOptions {
            http: "127.0.0.1:18684".parse().unwrap(),
            data: "127.0.0.1:18685".parse().unwrap(),
            auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
            tls: Some(tls.clone()),
            ..Default::default()
        };
        let server = Server::start(&engine, opts);
        let r = server.rt.block_on(https_get(18684, &p.ca, None, TOKEN)).unwrap();
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        let r = server.rt.block_on(https_get(18684, &p.ca, None, "wrong-token-000000")).unwrap();
        assert!(r.starts_with("HTTP/1.1 401"), "{r}");
        // Plain HTTP on the TLS port gets no answer.
        let mut s = std::net::TcpStream::connect("127.0.0.1:18684").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let _ =
            s.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let mut buf = String::new();
        let _ = s.read_to_string(&mut buf);
        assert!(!buf.contains("200 OK"), "{buf}");
        server.stop();

        // Mutual TLS: a client certificate signed by the CA is required.
        let opts = ServeOptions {
            http: "127.0.0.1:18686".parse().unwrap(),
            data: "127.0.0.1:18687".parse().unwrap(),
            auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
            tls: Some(camtensor_service::TlsOptions {
                client_ca: Some(p.ca.clone().into()),
                ..tls
            }),
            ..Default::default()
        };
        let server = Server::start(&engine, opts);
        let (cert, key) = (p.dir.join("client.pem"), p.dir.join("client.key"));
        let r = server.rt.block_on(https_get(18686, &p.ca, Some((&cert, &key)), TOKEN)).unwrap();
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        let r = server.rt.block_on(https_get(18686, &p.ca, None, TOKEN));
        assert!(r.map_or(true, |s| !s.contains("200")), "no client certificate must fail");
        server.stop();
        engine.shutdown();
        let _ = std::fs::remove_dir_all(&p.dir);
    }
}

/// `memory: cuda` on an engine without GPU tensors: authenticated first,
/// then a host-memory subscription with the reason; protocol-1 clients are
/// unaffected. No GPU needed.
#[test]
fn gpu_memory_request_falls_back_to_host_memory() {
    use std::io::{BufRead, BufReader};
    let engine = engine();
    let (hp, dp) = (18688, 18689);
    let opts = ServeOptions {
        http: format!("127.0.0.1:{hp}").parse().unwrap(),
        data: format!("127.0.0.1:{dp}").parse().unwrap(),
        auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
        ..Default::default()
    };
    let server = Server::start(&engine, opts);
    let addr = format!("127.0.0.1:{dp}");
    let raw = |line: &str| {
        let mut s = std::net::TcpStream::connect(&addr).unwrap();
        writeln!(s, "{line}").unwrap();
        let mut r = BufReader::new(s.try_clone().unwrap());
        let mut l = String::new();
        r.read_line(&mut l).unwrap();
        (s, serde_json::from_str::<serde_json::Value>(&l).unwrap())
    };

    // No token: refused before anything is allocated.
    let (_s, m) = raw(
        r#"{"op":"subscribe","output":"det","memory":"cuda","pid":1,"cuda_devices":["GPU-x"]}"#,
    );
    assert_eq!(m["op"], "error");
    assert!(m["message"].as_str().unwrap().contains("unauthorized"));

    // Raw protocol-2 request: host memory, with the reason.
    let (mut s, m) = raw(&format!(
        r#"{{"op":"subscribe","output":"det","memory":"cuda","pid":1,"cuda_devices":["GPU-x"],"token":"{TOKEN}"}}"#
    ));
    assert_eq!(m["op"], "subscribed", "{m}");
    assert_eq!(m["protocol"], 2);
    assert_eq!(m["memory"], "host");
    assert!(m["fallback"].as_str().unwrap().contains("host memory"), "{m}");
    assert!(!m["shm_path"].as_str().unwrap().is_empty());
    writeln!(s, r#"{{"op":"ready"}}"#).unwrap();
    drop(s);

    // Protocol-1 request (no `memory`, no `ready`): unchanged answer.
    let (_s, m) = raw(&format!(r#"{{"op":"subscribe","output":"det","token":"{TOKEN}"}}"#));
    assert_eq!(m["op"], "subscribed");
    assert_eq!(m["memory"], "host");
    assert!(m.get("fallback").is_none());

    // Client API: falls back transparently and says why.
    let opts = camtensor_client::ClientOptions {
        token: Some(TOKEN.into()),
        memory: camtensor_client::Memory::Cuda,
        ..Default::default()
    };
    let c = camtensor_client::Client::connect_with(&addr, "det", &opts).unwrap();
    assert_eq!(c.memory(), camtensor_client::Memory::Host);
    assert!(c.fallback().is_some());
    drop(c);
    server.stop();
    engine.shutdown();
}
