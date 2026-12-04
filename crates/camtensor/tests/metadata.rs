//! Metadata channel: publish, in-process WebSocket server (auth, routes,
//! slow clients) and MQTT (with a fake broker). No camera needed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use camtensor::{
    Affine2, Coords, Detection, Device, Engine, EngineConfig, FrameMeta, MetadataServerOptions,
    PublishOptions, ResizeMode,
};

const TOKEN: &str = "test-token-0123456789";

fn engine() -> Engine {
    Engine::new(EngineConfig { device: Device::Cpu, ..Default::default() }).unwrap()
}

fn meta(stream: &str, seq: u64) -> FrameMeta {
    FrameMeta {
        stream_id: Arc::from(stream),
        seq,
        pts: seq as i64 * 3600,
        keyframe: false,
        src_width: 1920,
        src_height: 1080,
        transform: Affine2::fit(1920.0, 1080.0, 640.0, 640.0, ResizeMode::Letterbox),
        capture_time_ns: Some(1_700_000_000_000_000_000),
        rtp_timestamp: Some(123_456 + seq as u32 * 3600),
        recv_time_ns: 1,
        ready_time_ns: 2,
        dropped_since_last: 0,
    }
}

fn person() -> Vec<Detection> {
    // Centre of the letterboxed image: x 160..480, y 140..500 -> whole frame width/2.
    vec![Detection {
        track_id: Some(7),
        ..Detection::new([160.0, 140.0, 480.0, 500.0], 0.9, "person")
    }]
}

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn ws(url: &str, bearer: Option<&str>) -> Result<Ws, tokio_tungstenite::tungstenite::Error> {
    let mut req = url.into_client_request()?;
    if let Some(t) = bearer {
        req.headers_mut().insert("Authorization", format!("Bearer {t}").parse().unwrap());
    }
    tokio_tungstenite::connect_async(req).await.map(|(s, _)| s)
}

async fn next_json(s: &mut Ws) -> serde_json::Value {
    loop {
        let m = tokio::time::timeout(Duration::from_secs(5), s.next())
            .await
            .expect("message within 5 s")
            .expect("open")
            .expect("ok");
        if let Message::Text(t) = m {
            return serde_json::from_str(&t).unwrap();
        }
    }
}

fn status_of(e: tokio_tungstenite::tungstenite::Error) -> u16 {
    match e {
        tokio_tungstenite::tungstenite::Error::Http(r) => r.status().as_u16(),
        other => panic!("expected an HTTP error, got {other}"),
    }
}

#[test]
fn websocket_server_auth_routes_and_schema() {
    let eng = engine();
    let addr = eng
        .serve_metadata(
            "127.0.0.1:0",
            MetadataServerOptions { token: Some(TOKEN.into()), ..Default::default() },
        )
        .unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let base = format!("ws://{addr}");
        // Authentication.
        let e = ws(&format!("{base}/v1/metadata"), None).await.unwrap_err();
        assert_eq!(status_of(e), 401);
        let e =
            ws(&format!("{base}/v1/metadata"), Some("wrong-token-0123456789")).await.unwrap_err();
        assert_eq!(status_of(e), 401);
        let e = ws(&format!("{base}/nope?access_token={TOKEN}"), None).await.unwrap_err();
        assert_eq!(status_of(e), 404);
        let mut all = ws(&format!("{base}/v1/metadata"), Some(TOKEN)).await.unwrap();
        let mut cam = ws(&format!("{base}/v1/streams/cam/metadata?access_token={TOKEN}"), None)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;

        eng.publish(&meta("other", 1), &[]).unwrap();
        eng.publish(&meta("cam", 2), &person()).unwrap();
        let m = next_json(&mut all).await;
        assert_eq!(m["stream"], "other");
        let m = next_json(&mut all).await;
        assert_eq!(m["stream"], "cam");
        // The per-stream endpoint skipped "other".
        let c = next_json(&mut cam).await;
        assert_eq!(c, m);
        assert_eq!(m["v"], 1);
        assert_eq!(m["type"], "objects");
        assert_eq!(m["seq"], 2);
        assert_eq!(m["rtp_timestamp"], 123_456 + 2 * 3600);
        assert_eq!(m["capture_time"], "2023-11-14T22:13:20.000Z");
        assert_eq!((m["width"].as_u64(), m["height"].as_u64()), (Some(1920), Some(1080)));
        let o = &m["objects"][0];
        assert_eq!(o["class"], "person");
        assert_eq!(o["track_id"], 7);
        let b: Vec<f64> = serde_json::from_value(o["box"].clone()).unwrap();
        let want = [0.25, 0.0, 0.5, 1.0];
        for (x, w) in b.iter().zip(want) {
            assert!((x - w).abs() < 1e-4, "{b:?}");
        }
        // Clients may send pings; the server keeps going.
        all.send(Message::Ping(vec![1u8].into())).await.unwrap();
        eng.publish_with(
            &meta("cam", 3),
            &[Detection { bbox: [0.0, 0.0, 0.5, 0.5], ..Default::default() }],
            &PublishOptions { coords: Coords::Normalized, extra: serde_json::json!({"fps": 25}) },
        )
        .unwrap();
        let m = loop {
            let m = next_json(&mut all).await;
            if m["seq"] == 3 {
                break m;
            }
        };
        assert_eq!(m["extra"]["fps"], 25);
        assert_eq!(m["objects"][0]["box"], serde_json::json!([0.0, 0.0, 0.5, 0.5]));
        assert!(eng.stats().metadata.subscribers >= 2);
    });
    eng.shutdown();
}

#[test]
fn exposure_requires_token() {
    let eng = engine();
    let e = eng.serve_metadata("0.0.0.0:0", MetadataServerOptions::default()).unwrap_err();
    assert!(e.to_string().contains("without a token"), "{e}");
    // `insecure` is covered by the `exposure` unit test: binding 0.0.0.0 here
    // would make the Windows firewall ask about every rebuilt test binary.
    let short = MetadataServerOptions { token: Some("short".into()), ..Default::default() };
    assert!(eng.serve_metadata("127.0.0.1:0", short).is_err());
    eng.shutdown();
}

/// Without a token, web pages of other origins and DNS-rebound host names
/// are refused; a client that never completes the handshake is dropped.
#[test]
fn no_token_refuses_other_origins_and_stalled_handshakes() {
    let eng = engine();
    let addr = eng.serve_metadata("127.0.0.1:0", MetadataServerOptions::default()).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let url = format!("ws://{addr}/v1/metadata");
        let with = |name: &'static str, value: &str| {
            let mut req = url.as_str().into_client_request().unwrap();
            req.headers_mut().insert(name, value.parse().unwrap());
            req
        };
        let status = |r: Result<_, tokio_tungstenite::tungstenite::Error>| match r {
            Ok(_) => 101,
            Err(e) => status_of(e),
        };
        let r = tokio_tungstenite::connect_async(with("Origin", "https://evil.example")).await;
        assert_eq!(status(r.map(|_| ())), 403);
        let r = tokio_tungstenite::connect_async(with("Host", "rebind.evil.example")).await;
        assert_eq!(status(r.map(|_| ())), 403);
        let r = tokio_tungstenite::connect_async(with("Origin", "http://localhost:8080")).await;
        assert_eq!(status(r.map(|_| ())), 101);
        assert!(ws(&url, None).await.is_ok());

        // Stalled handshake: closed after 10 s.
        use tokio::io::AsyncReadExt;
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let t0 = Instant::now();
        let mut buf = [0u8; 16];
        let n = tokio::time::timeout(Duration::from_secs(20), s.read(&mut buf)).await;
        assert!(matches!(n, Ok(Ok(0)) | Ok(Err(_))), "{n:?}");
        assert!(t0.elapsed() >= Duration::from_secs(9), "{:?}", t0.elapsed());
    });
    eng.shutdown();
}

#[test]
fn slow_clients_never_block_publishers() {
    let cfg = EngineConfig::from_yaml("device: cpu\nmetadata: {queue: 16}").unwrap();
    let eng = Engine::new(cfg).unwrap();
    let addr = eng.serve_metadata("127.0.0.1:0", MetadataServerOptions::default()).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    // A client that connects and never reads.
    let _stalled = rt.block_on(ws(&format!("ws://{addr}/v1/metadata"), None)).unwrap();
    let mut rx = eng.subscribe_metadata(None);
    std::thread::sleep(Duration::from_millis(100));
    let big: Vec<Detection> =
        (0..50).map(|i| Detection::new([i as f32, 0.0, 10.0, 10.0], 0.5, "x")).collect();
    let t0 = Instant::now();
    for i in 0..5000 {
        eng.publish(&meta("cam", i), &big).unwrap();
    }
    let took = t0.elapsed();
    assert!(took < Duration::from_secs(5), "publishing took {took:?}");
    // The in-process receiver kept only the newest messages.
    let first = rx.recv_timeout(Some(Duration::from_secs(1))).unwrap();
    assert!(first.message.seq >= 5000 - 16, "seq {}", first.message.seq);
    assert!(rx.lost() > 0);
    let st = eng.stats();
    assert_eq!(st.metadata.published, 5000);
    assert!(st.metadata.dropped > 0);
    assert!(eng.stats().to_prometheus().contains("camtensor_metadata_published_total 5000"));
    eng.shutdown();
    // Queued messages are still delivered, then the receiver reports Closed.
    let end = loop {
        if let Err(e) = rx.recv_timeout(Some(Duration::from_secs(1))) {
            break e;
        }
    };
    assert!(matches!(end, camtensor::Error::Closed), "{end}");
}

#[cfg(feature = "mqtt")]
#[test]
fn mqtt_publishes_to_broker() {
    use std::io::{Read, Write};
    // Fake MQTT 3.1.1 broker: CONNACK, then collect PUBLISH packets.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = std::sync::mpsc::channel::<(String, Vec<u8>, u8)>();
    std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let read_packet = |s: &mut std::net::TcpStream| -> Option<(u8, Vec<u8>)> {
            let mut h = [0u8; 1];
            s.read_exact(&mut h).ok()?;
            let (mut len, mut shift) = (0usize, 0);
            loop {
                let mut b = [0u8; 1];
                s.read_exact(&mut b).ok()?;
                len |= usize::from(b[0] & 0x7f) << shift;
                if b[0] & 0x80 == 0 {
                    break;
                }
                shift += 7;
            }
            let mut body = vec![0u8; len];
            s.read_exact(&mut body).ok()?;
            Some((h[0], body))
        };
        let (h, body) = read_packet(&mut s).unwrap();
        assert_eq!(h, 0x10);
        assert_eq!(&body[..6], b"\0\x04MQTT");
        s.write_all(&[0x20, 0x02, 0x00, 0x00]).unwrap();
        while let Some((h, body)) = read_packet(&mut s) {
            if h & 0xf0 == 0x30 {
                let qos = (h >> 1) & 3;
                let tl = u16::from_be_bytes([body[0], body[1]]) as usize;
                let topic = String::from_utf8(body[2..2 + tl].to_vec()).unwrap();
                let mut off = 2 + tl;
                if qos > 0 {
                    let id = [body[off], body[off + 1]];
                    off += 2;
                    s.write_all(&[0x40, 0x02, id[0], id[1]]).unwrap(); // PUBACK
                }
                let _ = tx.send((topic, body[off..].to_vec(), qos));
            }
        }
    });
    let cfg = EngineConfig::from_yaml(&format!(
        "device: cpu\nmetadata: {{mqtt: {{broker: 'mqtt://127.0.0.1:{port}', qos: 1, topic: 'site/{{stream}}/objects'}}}}"
    ))
    .unwrap();
    let eng = Engine::new(cfg).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let (topic, payload, qos) = loop {
        // Publish until the publisher is connected and forwards one.
        eng.publish(&meta("cam1", 1), &person()).unwrap();
        if let Ok(m) = rx.recv_timeout(Duration::from_millis(100)) {
            break m;
        }
        assert!(Instant::now() < deadline, "no MQTT publish received");
    };
    assert_eq!(topic, "site/cam1/objects");
    assert_eq!(qos, 1);
    let v: serde_json::Value = serde_json::from_slice(&payload).unwrap();
    assert_eq!(v["objects"][0]["class"], "person");
    assert!(camtensor::capabilities().mqtt);
    eng.shutdown();
}

#[cfg(not(feature = "mqtt"))]
#[test]
fn mqtt_needs_feature() {
    let cfg =
        EngineConfig::from_yaml("device: cpu\nmetadata: {mqtt: {broker: 'mqtt://127.0.0.1:1'}}")
            .unwrap();
    let e = Engine::new(cfg).unwrap_err();
    assert!(e.to_string().contains("mqtt"), "{e}");
}
