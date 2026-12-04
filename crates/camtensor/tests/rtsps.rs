//! RTSPS end to end: MediaMTX in strict encryption mode (RTSP over TLS
//! only, digest authentication) with a certificate generated here, an
//! FFmpeg publisher, and engines that must receive and decode frames with
//! a pinned fingerprint, a private CA and `verify: false`; wrong
//! certificates must be rejected, and the stream must come back after the
//! server restarts. Skipped when MediaMTX/FFmpeg are not available.

#![cfg(feature = "tls")]

#[path = "../../camtensor-ingest/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use camtensor::{
    DType, Device, Engine, EngineConfig, OutputConfig, StreamConfig, TensorSpec, TlsConfig,
};
use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair, KeyUsagePurpose};
use sha2::{Digest, Sha256};

const PORT: u16 = 18940;

fn ffmpeg_dir() {
    if std::env::var_os("CAMTENSOR_FFMPEG_DIR").is_none() {
        let dev = r"D:\github\portfolio\.devdeps\ffmpeg-n8.1-latest-win64-lgpl-shared-8.1\bin";
        if Path::new(dev).is_dir() {
            // SAFETY: set before any engine thread starts.
            unsafe { std::env::set_var("CAMTENSOR_FFMPEG_DIR", dev) };
        }
    }
}

struct Certs {
    ca: PathBuf,
    /// SHA-256 of the server certificate, `AB:CD:..`.
    fingerprint: String,
}

/// A test CA and a server certificate for `127.0.0.1`/`localhost` signed by it.
fn make_certs(dir: &Path) -> Certs {
    let ca_key = KeyPair::generate().unwrap();
    let mut ca = CertificateParams::new(Vec::<String>::new()).unwrap();
    ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca.distinguished_name.push(DnType::CommonName, "camtensor test CA");
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let ca_cert = ca.self_signed(&ca_key).unwrap();
    let issuer = Issuer::new(ca, ca_key);
    let key = KeyPair::generate().unwrap();
    let mut leaf =
        CertificateParams::new(vec!["127.0.0.1".to_owned(), "localhost".to_owned()]).unwrap();
    leaf.distinguished_name.push(DnType::CommonName, "camtensor test server");
    let cert = leaf.signed_by(&key, &issuer).unwrap();
    std::fs::write(dir.join("ca.pem"), ca_cert.pem()).unwrap();
    std::fs::write(dir.join("server.crt"), cert.pem()).unwrap();
    std::fs::write(dir.join("server.key"), key.serialize_pem()).unwrap();
    let fp = Sha256::digest(cert.der().as_ref());
    let fingerprint = fp.iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(":");
    Certs { ca: dir.join("ca.pem"), fingerprint }
}

/// MediaMTX with RTSPS only (`rtspEncryption: strict`) and digest
/// authentication: anyone may publish, `viewer:secret` may read.
fn start_mediamtx(exe: &Path, dir: &Path) -> common::Proc {
    let yml = format!(
        "logLevel: info
api: no
rtsp: yes
rtspTransports: [tcp]
rtspEncryption: strict
rtspsAddress: 127.0.0.1:{PORT}
rtspServerKey: server.key
rtspServerCert: server.crt
rtspAuthMethods: [digest]
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
authInternalUsers:
  - user: any
    pass:
    ips: []
    permissions:
      - action: publish
  - user: viewer
    pass: secret
    ips: []
    permissions:
      - action: read
paths:
  all_others:
"
    );
    std::fs::write(dir.join("mediamtx.yml"), yml).unwrap();
    let log = std::fs::File::create(dir.join("mediamtx.log")).unwrap();
    let child = Command::new(exe)
        .arg(dir.join("mediamtx.yml"))
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .expect("start mediamtx");
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(("127.0.0.1", PORT)).is_err() {
        assert!(Instant::now() < deadline, "mediamtx did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    common::Proc(Some(child))
}

/// FFmpeg publishing H.264 over RTSPS (it does not verify the certificate).
fn publish(ffmpeg: &Path) -> common::Proc {
    let child = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-re", "-f", "lavfi", "-i"])
        .arg("testsrc2=size=320x240:rate=15")
        .args(["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "15"])
        .args(["-pix_fmt", "yuv420p", "-f", "rtsp", "-rtsp_transport", "tcp", "-tls_verify", "0"])
        .arg(format!("rtsps://127.0.0.1:{PORT}/cam"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start ffmpeg");
    common::Proc(Some(child))
}

fn engine(url: &str, tls: TlsConfig) -> Engine {
    let mut cfg = EngineConfig { device: Device::Auto, ..Default::default() };
    cfg.outputs.insert(
        "o".into(),
        OutputConfig {
            tensor: TensorSpec { width: 64, height: 64, dtype: DType::U8, ..Default::default() },
            ..Default::default()
        },
    );
    let mut s = StreamConfig::new("cam", url, &["o"]);
    s.max_reconnect_ms = 1000;
    s.tls = tls;
    cfg.streams.push(s);
    Engine::new(cfg).expect("engine")
}

/// Waits for `n` decoded images; returns false on timeout.
fn images(engine: &Engine, n: usize, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let mut got = 0;
    while Instant::now() < deadline {
        if let Ok(b) = engine.recv("o", Some(Duration::from_millis(200))) {
            got += b.valid_count();
            if got >= n {
                return true;
            }
        }
    }
    false
}

fn last_error(engine: &Engine) -> String {
    engine.stats().streams[0].last_error.clone().unwrap_or_default()
}

/// Waits until the stream reports an error containing `what`.
fn wait_error(engine: &Engine, what: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let e = last_error(engine);
        if e.contains(what) {
            return e;
        }
        assert!(Instant::now() < deadline, "expected an error with {what:?}, got {e:?}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn rtsps_strict_mediamtx() {
    let Some((mtx_exe, ffmpeg)) = common::tools("rtsps") else { return };
    ffmpeg_dir();
    let dir = std::env::temp_dir().join(format!("camtensor-rtsps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let certs = make_certs(&dir);
    let mut mtx = start_mediamtx(&mtx_exe, &dir);
    let mut publisher = publish(&ffmpeg);
    std::thread::sleep(Duration::from_secs(2));
    let url = format!("rtsps://viewer:secret@127.0.0.1:{PORT}/cam");
    let log = || std::fs::read_to_string(dir.join("mediamtx.log")).unwrap_or_default();

    // 1. Pinned certificate (and digest auth through the TLS proxy).
    let pinned = TlsConfig { fingerprint: Some(certs.fingerprint.clone()), ..Default::default() };
    let e = engine(&url, pinned.clone());
    assert!(images(&e, 10, Duration::from_secs(30)), "pinned: {:#?}\n{}", e.stats(), log());
    let st = e.stats();
    let s = &st.streams[0];
    assert_eq!((s.codec.as_deref(), s.width, s.height), (Some("h264"), 320, 240));
    assert!(s.frames >= 10);
    assert!(!s.url.contains("secret"), "{}", s.url);

    // 2. Reconnect: restart the server; the stream comes back through a
    //    new proxy and TLS session.
    mtx.kill();
    publisher.kill();
    let deadline = Instant::now() + Duration::from_secs(20);
    while e.stats().streams[0].connected {
        assert!(Instant::now() < deadline, "still connected after the server stopped");
        std::thread::sleep(Duration::from_millis(100));
    }
    mtx = start_mediamtx(&mtx_exe, &dir);
    publisher = publish(&ffmpeg);
    let deadline = Instant::now() + Duration::from_secs(40);
    while e.stats().streams[0].reconnects == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    let frames_before = e.stats().streams[0].frames;
    assert!(images(&e, 10, Duration::from_secs(40)), "after restart: {:#?}\n{}", e.stats(), log());
    assert!(e.stats().streams[0].frames > frames_before);
    assert!(e.stats().streams[0].reconnects >= 1);
    e.shutdown();

    // 3. Private CA with host name (IP SAN) verification.
    let ca = TlsConfig { ca: Some(certs.ca.to_string_lossy().into_owned()), ..Default::default() };
    let e = engine(&url, ca);
    assert!(images(&e, 5, Duration::from_secs(30)), "ca: {:#?}", e.stats());
    e.shutdown();

    // 4. verify: false (insecure) also works.
    let e = engine(&url, TlsConfig { verify: false, ..Default::default() });
    assert!(images(&e, 5, Duration::from_secs(30)), "insecure: {:#?}", e.stats());
    e.shutdown();

    // 5. Rejected: default roots (self-signed test CA), wrong pin, wrong password.
    let e = engine(&url, TlsConfig::default());
    let err = wait_error(&e, "invalid peer certificate");
    assert!(err.contains(&certs.fingerprint), "{err}");
    assert!(!images(&e, 1, Duration::from_secs(2)));
    e.shutdown();
    let wrong = TlsConfig { fingerprint: Some("00".repeat(32)), ..Default::default() };
    let e = engine(&url, wrong);
    wait_error(&e, "fingerprint mismatch");
    e.shutdown();
    let e = engine(&format!("rtsps://viewer:wrong@127.0.0.1:{PORT}/cam"), pinned);
    wait_error(&e, "401");
    e.shutdown();

    drop(publisher);
    drop(mtx);
    let _ = std::fs::remove_dir_all(&dir);
}
