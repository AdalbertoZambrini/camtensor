//! `/v1/discover` request validation (no probe is sent: every request here
//! is rejected before discovery starts).

use std::io::{Read, Write};
use std::time::Duration;

use camtensor::{Device, Engine, EngineConfig};

fn http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let code = r.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, r.split("\r\n\r\n").nth(1).unwrap_or("").to_string())
}

#[test]
fn discover_rejects_bad_requests() {
    let engine = Engine::new(EngineConfig { device: Device::Cpu, ..Default::default() }).unwrap();
    let opts = camtensor_service::ServeOptions {
        http: "127.0.0.1:18950".parse().unwrap(),
        data: "127.0.0.1:18951".parse().unwrap(),
        ..Default::default()
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let server = rt.spawn(camtensor_service::serve(engine.clone(), opts, async {
        let _ = rx.await;
    }));
    std::thread::sleep(Duration::from_millis(300));

    // Credentials never in the URL.
    let (code, body) = http(18950, "GET", "/v1/discover?user=admin&password=x", "");
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("POST"), "{body}");
    assert_eq!(http(18950, "GET", "/v1/discover?timeout=0", "").0, 400);
    assert_eq!(http(18950, "POST", "/v1/discover", r#"{"timeout": 120}"#).0, 400);
    assert_eq!(http(18950, "POST", "/v1/discover", r#"{"bogus": 1}"#).0, 422);

    let _ = tx.send(());
    let _ = rt.block_on(server);
    engine.shutdown();
}
