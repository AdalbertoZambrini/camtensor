//! Clip endpoints: auth, listing, download with ranges, path traversal
//! attempts, and (with MediaMTX + FFmpeg) a clip recorded through REST.

#[path = "../../camtensor-ingest/tests/common/mod.rs"]
mod common;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use camtensor::core::Seconds;
use camtensor::{
    Device, Engine, EngineConfig, OutputConfig, RecordConfig, StreamConfig, TensorSpec,
};
use camtensor_service::{AuthOptions, ServeOptions};

const TOKEN: &str = "clips-token-0123456789abc";
const SECRET: &[u8] = b"TOP-SECRET-OUTSIDE-THE-CLIPS-DIR";

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ct-svc-clips-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn engine(clips: &Path, streams: Vec<StreamConfig>) -> Engine {
    let mut cfg = EngineConfig { device: Device::Cpu, ..Default::default() };
    cfg.outputs.insert(
        "o".into(),
        OutputConfig {
            tensor: TensorSpec { width: 32, height: 32, ..Default::default() },
            ..Default::default()
        },
    );
    cfg.record = Some(RecordConfig {
        dir: clips.display().to_string(),
        pre: Seconds(1.0),
        post: Seconds(2.0),
        ..Default::default()
    });
    cfg.streams = streams;
    Engine::new(cfg).unwrap()
}

/// Raw HTTP/1.1 request: `(status, headers, body)`. The path is sent as
/// given (no normalisation), like a hostile client would.
fn http(
    port: u16,
    method: &str,
    path: &str,
    body: &str,
    token: Option<&str>,
    extra: &str,
) -> (u16, String, Vec<u8>) {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut r = Vec::new();
    s.read_to_end(&mut r).unwrap();
    let split = r.windows(4).position(|w| w == b"\r\n\r\n").expect("header end");
    let head = String::from_utf8_lossy(&r[..split]).into_owned();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, head, r[split + 4..].to_vec())
}

struct Server {
    rt: tokio::runtime::Runtime,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Server {
    fn start(engine: &Engine, http: u16) -> Self {
        let opts = ServeOptions {
            http: format!("127.0.0.1:{http}").parse().unwrap(),
            data: format!("127.0.0.1:{}", http + 1).parse().unwrap(),
            auth: AuthOptions { token: Some(TOKEN.into()), ..Default::default() },
            ..Default::default()
        };
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        rt.spawn(camtensor_service::serve(engine.clone(), opts, async {
            let _ = rx.await;
        }));
        std::thread::sleep(Duration::from_millis(300));
        Self { rt, stop: Some(tx) }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        std::thread::sleep(Duration::from_millis(100));
        let _ = &self.rt;
    }
}

#[test]
fn clip_endpoints_require_auth_and_stay_in_the_clips_dir() {
    let root = tmpdir("auth");
    let clips = root.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    let mp4: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(clips.join("cam1-20261201T100000040Z.mp4"), &mp4).unwrap();
    std::fs::write(clips.join("cam1-20261201T100000040Z.json"), b"{\"v\":1}").unwrap();
    std::fs::write(clips.join("notes.txt"), SECRET).unwrap();
    std::fs::write(clips.join("half.mp4.part"), SECRET).unwrap();
    std::fs::write(root.join("secret.mp4"), SECRET).unwrap();
    std::fs::write(root.join("secret.json"), SECRET).unwrap();
    // A link inside the clips directory pointing outside (needs privileges
    // on Windows; skipped when it cannot be created).
    #[cfg(unix)]
    let linked =
        std::os::unix::fs::symlink(root.join("secret.mp4"), clips.join("link.mp4")).is_ok();
    #[cfg(windows)]
    let linked =
        std::os::windows::fs::symlink_file(root.join("secret.mp4"), clips.join("link.mp4")).is_ok();

    let e = engine(&clips, Vec::new());
    let port = 19370;
    let _srv = Server::start(&e, port);
    let get = |path: &str, token: Option<&str>| http(port, "GET", path, "", token, "");

    // Authentication on every clip endpoint.
    for (m, p) in [
        ("GET", "/v1/clips"),
        ("GET", "/v1/clips/cam1-20261201T100000040Z.mp4"),
        ("POST", "/v1/streams/cam1/clips"),
    ] {
        let (code, head, _) = http(port, m, p, "", None, "");
        assert_eq!(code, 401, "{m} {p}: {head}");
        let (code, _, _) = http(port, m, p, "", Some("wrong-token-0123456789"), "");
        assert_eq!(code, 401, "{m} {p} with a wrong token");
    }

    // Listing: only finished clip files.
    let (code, _, body) = get("/v1/clips", Some(TOKEN));
    assert_eq!(code, 200);
    let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let mut names: Vec<&str> =
        list.as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    names.sort();
    // Symbolic links are neither listed nor served.
    assert_eq!(names, vec!["cam1-20261201T100000040Z.json", "cam1-20261201T100000040Z.mp4"]);
    eprintln!("symlink case covered: {linked}");

    // Download, full and ranged.
    let (code, head, body) = get("/v1/clips/cam1-20261201T100000040Z.mp4", Some(TOKEN));
    assert_eq!(code, 200, "{head}");
    assert!(head.to_ascii_lowercase().contains("content-type: video/mp4"), "{head}");
    assert!(head.to_ascii_lowercase().contains("accept-ranges: bytes"));
    assert_eq!(body, mp4);
    let (code, head, body) = http(
        port,
        "GET",
        "/v1/clips/cam1-20261201T100000040Z.mp4",
        "",
        Some(TOKEN),
        "Range: bytes=10-19\r\n",
    );
    assert_eq!(code, 206, "{head}");
    assert!(head.to_ascii_lowercase().contains("content-range: bytes 10-19/1000"), "{head}");
    assert_eq!(body, &mp4[10..20]);
    let (code, _, _) = http(
        port,
        "GET",
        "/v1/clips/cam1-20261201T100000040Z.mp4",
        "",
        Some(TOKEN),
        "Range: bytes=5000-\r\n",
    );
    assert_eq!(code, 416);
    let (code, head, _) = get("/v1/clips/cam1-20261201T100000040Z.json", Some(TOKEN));
    assert_eq!(code, 200);
    assert!(head.to_ascii_lowercase().contains("application/json"));

    // Path traversal and other names outside the contract.
    for p in [
        "/v1/clips/..%2Fsecret.mp4",
        "/v1/clips/%2e%2e%2fsecret.mp4",
        "/v1/clips/..%5Csecret.mp4",
        "/v1/clips/..%2F..%2F..%2Fsecret.json",
        "/v1/clips/../secret.mp4",
        "/v1/clips/clips/../../secret.mp4",
        "/v1/clips/%2E%2E",
        "/v1/clips/notes.txt",
        "/v1/clips/half.mp4.part",
        "/v1/clips/secret.mp4%00.mp4",
        "/v1/clips/C:%5CWindows%5Cwin.ini",
        "/v1/clips/%2Fetc%2Fpasswd",
        "/v1/clips/link.mp4",
        "/v1/clips/missing.mp4",
    ] {
        let (code, head, body) = get(p, Some(TOKEN));
        assert!(matches!(code, 400 | 404), "{p}: {code} {head}");
        assert!(!body.windows(SECRET.len()).any(|w| w == SECRET), "{p} leaked the secret file");
    }

    // Triggers: unknown stream, malformed bodies.
    let (code, _, _) = http(port, "POST", "/v1/streams/nope/clips", "{}", Some(TOKEN), "");
    assert_eq!(code, 404);
    let (code, _, _) =
        http(port, "POST", "/v1/streams/nope/clips", "{\"pre\": \"soon\"}", Some(TOKEN), "");
    assert_eq!(code, 400);
    let (code, _, _) =
        http(port, "POST", "/v1/streams/nope/clips", "{\"bogus\": 1}", Some(TOKEN), "");
    assert_eq!(code, 400);
    drop(_srv);
    e.shutdown();
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn records_a_clip_through_rest() {
    let Some((mtx_exe, ffmpeg)) = common::tools("service clips") else { return };
    if std::env::var_os("CAMTENSOR_FFMPEG_DIR").is_none() {
        let dev = r"D:\github\portfolio\.devdeps\ffmpeg-n8.1-latest-win64-lgpl-shared-8.1\bin";
        if Path::new(dev).is_dir() {
            // SAFETY: set at test start before the engine reads it.
            unsafe { std::env::set_var("CAMTENSOR_FFMPEG_DIR", dev) };
        }
    }
    let root = tmpdir("rest");
    let mtx = common::MediaMtx::start(&mtx_exe, 19350);
    let _p = common::publish(&ffmpeg, &mtx.url("cam"), "640x360", common::H265);
    mtx.wait_ready("cam", Duration::from_secs(15));
    let e = engine(&root, vec![StreamConfig::new("cam", mtx.url("cam"), &["o"])]);
    let port = 19360;
    let _srv = Server::start(&e, port);
    std::thread::sleep(Duration::from_secs(2)); // fill the pre-event buffer

    let (code, head, body) = http(
        port,
        "POST",
        "/v1/streams/cam/clips",
        r#"{"pre": "1s", "post": 2, "reason": "rest"}"#,
        Some(TOKEN),
        "",
    );
    assert_eq!(code, 202, "{head} {}", String::from_utf8_lossy(&body));
    let r: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let name = r["name"].as_str().unwrap().to_string();
    assert_eq!(r["url"], format!("/v1/clips/{name}.mp4"));
    // An empty body extends the same clip.
    let (code, _, body) = http(port, "POST", "/v1/streams/cam/clips", "", Some(TOKEN), "");
    assert_eq!(code, 202);
    let again: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(again["name"], name.as_str());

    // The sidecar is written last.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (_, _, body) = http(port, "GET", "/v1/clips", "", Some(TOKEN), "");
        let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if list.as_array().unwrap().iter().any(|c| c["name"] == format!("{name}.json")) {
            break;
        }
        assert!(Instant::now() < deadline, "clip never finished: {list}");
        std::thread::sleep(Duration::from_millis(200));
    }
    let (code, _, side) = http(port, "GET", &format!("/v1/clips/{name}.json"), "", Some(TOKEN), "");
    assert_eq!(code, 200);
    let side: serde_json::Value = serde_json::from_slice(&side).unwrap();
    assert_eq!(side["reason"], "rest");
    assert_eq!(side["triggers"].as_array().unwrap().len(), 2);
    let (code, _, mp4) = http(port, "GET", &format!("/v1/clips/{name}.mp4"), "", Some(TOKEN), "");
    assert_eq!(code, 200);
    assert_eq!(&mp4[4..8], b"ftyp");
    let probe = ffmpeg.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
    if probe.is_file() {
        let f = root.join("downloaded.mp4");
        std::fs::write(&f, &mp4).unwrap();
        let o = std::process::Command::new(&probe)
            .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
            .args(["-show_entries", "stream=codec_name,nb_read_frames", "-of", "csv=p=0"])
            .arg(&f)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(out.starts_with("hevc,"), "{out} {}", String::from_utf8_lossy(&o.stderr));
        let frames: u64 = out.trim().split(',').nth(1).unwrap().parse().unwrap();
        assert_eq!(frames, side["frames"].as_u64().unwrap());
    }
    drop(_srv);
    e.shutdown();
    let _ = std::fs::remove_dir_all(&root);
}
