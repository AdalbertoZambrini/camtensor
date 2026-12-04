//! ONVIF against a mock camera (WS-Discovery + SOAP device/media
//! services), and `onvif://` sources end to end with MediaMTX (skipped
//! when MediaMTX/FFmpeg are missing).

mod common;
mod onvif_mock;

use std::time::Duration;

use camtensor_ingest::onvif::{self, Client, DiscoverOptions};
use camtensor_ingest::{RtspSource, SourceConfig, SourceEvent};
use onvif_mock::{Auth, MockConfig, MockDevice};
use tokio::sync::mpsc;

fn opts(dev: &MockDevice, user: Option<&str>, pass: Option<&str>) -> DiscoverOptions {
    DiscoverOptions {
        timeout: Duration::from_millis(800),
        username: user.map(str::to_owned),
        password: pass.map(str::to_owned),
        bind: Some("127.0.0.1".parse().unwrap()),
        targets: vec![dev.udp],
        ..Default::default()
    }
}

/// A device whose `ProbeMatches` names another host than the one that
/// answered must not receive the credentials (it could be anyone on the
/// network answering for a victim address).
#[tokio::test]
async fn discovery_ignores_service_addresses_of_other_hosts() {
    // A "real" device the spoofer points at; it logs every request.
    let victim = MockDevice::start(MockConfig::default()).await;
    let spoof = MockDevice::start(MockConfig {
        xaddr: Some(format!("http://127.0.0.2:{}/onvif/device_service", victim.http.port())),
        ..Default::default()
    })
    .await;
    let found = onvif::discover(&opts(&spoof, Some("admin"), Some("s3cret!"))).await.unwrap();
    assert!(found.is_empty(), "{found:?}");
    assert!(victim.log().is_empty() && spoof.log().is_empty(), "{:?}", victim.log());
    // A host name (unverifiable) is ignored as well.
    let named = MockDevice::start(MockConfig {
        xaddr: Some("http://localhost/onvif/device_service".into()),
        ..Default::default()
    })
    .await;
    assert!(onvif::discover(&opts(&named, None, None)).await.unwrap().is_empty());
}

/// HTTP Basic over plain http:// sends the password in clear text: refused
/// unless explicitly allowed.
#[tokio::test]
async fn basic_over_http_needs_opt_in() {
    let dev = MockDevice::start(MockConfig { auth: Auth::HttpBasic, ..Default::default() }).await;
    let e = Client::connect(&dev.device_url(), Some("admin"), Some("s3cret!")).await.unwrap_err();
    assert!(e.to_string().contains("allow_basic_over_http"), "{e}");
    assert!(!dev.log().iter().any(|l| l.ends_with(" ok") && !l.starts_with("GetSystem")));
    let found = onvif::discover(&opts(&dev, Some("admin"), Some("s3cret!"))).await.unwrap();
    assert!(found[0].error.as_deref().unwrap().contains("allow_basic_over_http"));

    let allow = onvif::ClientOptions::default().allow_basic_over_http(true);
    let c = Client::connect_with(&dev.device_url(), Some("admin"), Some("s3cret!"), allow)
        .await
        .unwrap();
    assert_eq!(c.device_information().await.unwrap().manufacturer, "MockVision");
    let mut o = opts(&dev, Some("admin"), Some("s3cret!"));
    o.allow_basic_over_http = true;
    let found = onvif::discover(&o).await.unwrap();
    assert!(found[0].error.is_none(), "{:?}", found[0].error);

    let url = format!("onvif://admin:s3cret%21@{}/?profile=main", dev.http);
    assert!(onvif::resolve(&url, None, None).await.is_err());
    let r = onvif::resolve(&format!("{url}&allow_basic_over_http=1"), None, None).await.unwrap();
    assert_eq!(r.uri, "rtsp://admin:s3cret%21@127.0.0.1:1/main");
}

#[tokio::test]
async fn discovery_with_ws_security_and_clock_skew() {
    // The camera clock is an hour ahead: WS-Security timestamps must follow
    // it (the mock accepts +-30 s around its own clock).
    let dev = MockDevice::start(MockConfig { clock_skew: 3600, ..Default::default() }).await;
    dev.set_uri("main", "rtsp://10.0.0.5:554/main");

    // Without credentials: only what WS-Discovery tells.
    let found = onvif::discover(&opts(&dev, None, None)).await.unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    let d = &found[0];
    assert_eq!(d.name.as_deref(), Some("Mock Cam"));
    assert_eq!(d.hardware.as_deref(), Some("MC-1000"));
    assert_eq!(d.address, "127.0.0.1");
    assert_eq!(d.xaddrs, [dev.device_url()]);
    assert!(d.endpoint.starts_with("urn:uuid:"));
    assert!(d.info.is_none() && d.profiles.is_empty() && d.error.is_none());

    // With credentials: device information, Media2 profiles and stream URIs.
    let found = onvif::discover(&opts(&dev, Some("admin"), Some("s3cret!"))).await.unwrap();
    let d = &found[0];
    assert!(d.error.is_none(), "{:?}", d.error);
    let info = d.info.as_ref().unwrap();
    assert_eq!((info.manufacturer.as_str(), info.model.as_str()), ("MockVision", "MC-1000"));
    assert_eq!((info.firmware_version.as_str(), info.serial_number.as_str()), ("1.2.3", "SN0001"));
    let p: Vec<_> = d.profiles.iter().map(|p| (p.token.as_str(), p.media)).collect();
    assert_eq!(p, [("audio", 2), ("main", 2), ("sub", 2)]);
    let main = &d.profiles[1];
    assert_eq!(
        (main.codec.as_deref(), main.width, main.height, main.fps),
        (Some("h264"), Some(320), Some(240), Some(25.0))
    );
    assert_eq!(main.stream_uri.as_deref(), Some("rtsp://10.0.0.5:554/main"));
    assert!(d.profiles[0].codec.is_none() && d.profiles[0].stream_uri.is_none());
    assert!(dev.count("GetProfiles media2") >= 1, "{:?}", dev.log());
    assert_eq!(dev.log().iter().filter(|l| l.contains("denied")).count(), 0, "{:?}", dev.log());

    // The client measured the skew.
    let c = Client::connect(&dev.device_url(), Some("admin"), Some("s3cret!")).await.unwrap();
    assert!((c.clock_offset() - 3600).abs() <= 2, "offset {}", c.clock_offset());
    assert!(c.has_media2());

    // Wrong password: reported per device, flagged as an auth error.
    let found = onvif::discover(&opts(&dev, Some("admin"), Some("wrong"))).await.unwrap();
    let e = found[0].error.as_deref().unwrap();
    assert!(e.contains("NotAuthorized"), "{e}");
    let e = Client::connect(&dev.device_url(), Some("admin"), Some("wrong")).await.unwrap_err();
    assert!(e.is_auth(), "{e}");
}

#[tokio::test]
async fn http_digest_fallback_and_media1_capabilities() {
    // An older device: HTTP Digest only, no GetServices, Media1 only.
    let dev = MockDevice::start(MockConfig {
        auth: Auth::HttpDigest,
        media2: false,
        no_get_services: true,
        ..Default::default()
    })
    .await;
    dev.set_uri("sub", "rtsp://10.0.0.5/sub");
    let c = Client::connect(&dev.device_url(), Some("admin"), Some("s3cret!")).await.unwrap();
    assert!(!c.has_media2());
    let info = c.device_information().await.unwrap();
    assert_eq!(info.hardware_id, "HW42");
    let mut profiles = c.profiles().await.unwrap();
    assert_eq!(profiles.len(), 3);
    assert!(profiles.iter().all(|p| p.media == 1));
    assert_eq!((profiles[2].width, profiles[2].fps), (Some(160), Some(10.0)));
    c.fill_stream_uris(&mut profiles).await.unwrap();
    assert_eq!(profiles[2].stream_uri.as_deref(), Some("rtsp://10.0.0.5/sub"));
    let log = dev.log();
    assert!(log.contains(&"GetCapabilities ok".to_owned()), "{log:?}");
    // The first authenticated request was challenged; later ones are
    // authorised pre-emptively.
    let denied = log.iter().filter(|l| l.ends_with("denied 401")).count();
    assert_eq!(denied, 1, "{log:?}");

    // resolve(): onvif:// URL -> RTSP URI with the credentials added.
    let url = format!("onvif://admin:s3cret%21@{}/?profile=1", dev.http);
    let r = onvif::resolve(&url, None, None).await.unwrap();
    assert_eq!(r.profile.token, "main");
    assert_eq!(r.uri, "rtsp://admin:s3cret%21@127.0.0.1:1/main");
    let r = onvif::resolve(
        &format!("onvif://{}/?profile=sub", dev.http),
        Some("admin"),
        Some("s3cret!"),
    )
    .await
    .unwrap();
    // The URI names another host than the device: no credentials for it.
    assert_eq!(r.uri, "rtsp://10.0.0.5/sub");
    assert!(!r.same_host);
    let e = onvif::resolve(&url, None, Some("nope")).await.unwrap_err();
    assert!(e.is_auth(), "{e}");
    let e = onvif::resolve(&format!("onvif://admin:s3cret%21@{}/?profile=x", dev.http), None, None)
        .await
        .unwrap_err();
    assert!(e.to_string().contains("available: 0: audio"), "{e}");
}

/// `onvif://` source: the URI is resolved on every (re)connect, and the
/// ONVIF credentials are used for RTSP when the camera's URI has none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn onvif_source_resolves_on_every_reconnect() {
    let Some((mtx_exe, ffmpeg)) = common::tools("onvif_source") else { return };
    let mtx = common::MediaMtx::start(&mtx_exe, 18920);
    let _pub = common::publish(&ffmpeg, &mtx.url("cam"), "320x240", common::H264);
    mtx.wait_ready("cam", Duration::from_secs(15));

    let dev = MockDevice::start(MockConfig::default()).await;
    // First answer: a URI where nothing listens; the source must fail,
    // reconnect and resolve again.
    dev.set_uri("main", "rtsp://127.0.0.1:1/gone");
    let (tx, mut rx) = mpsc::channel(256);
    let mut cfg = SourceConfig::new("onvif", format!("onvif://admin:s3cret%21@{}/", dev.http));
    cfg.max_reconnect_ms = 500;
    let _h = RtspSource::spawn(&tokio::runtime::Handle::current(), cfg, tx);

    let res = tokio::time::timeout(Duration::from_secs(40), async {
        let mut packets = 0;
        let mut disconnects = 0;
        while packets < 30 {
            match rx.recv().await.expect("source ended") {
                SourceEvent::Disconnected { reason } => {
                    disconnects += 1;
                    eprintln!("disconnected: {reason}");
                    if disconnects == 1 {
                        dev.set_uri("main", &mtx.url("cam"));
                    }
                }
                SourceEvent::Packet(_) => packets += 1,
                _ => {}
            }
        }
        disconnects
    })
    .await;
    let disconnects = res.expect("no packets through onvif://");
    assert!(disconnects >= 1);
    assert!(dev.count("GetStreamUri ok") >= 2, "{:?}", dev.log());
}
