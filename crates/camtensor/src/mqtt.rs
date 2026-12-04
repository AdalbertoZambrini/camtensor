//! Minimal MQTT 3.1.1 publisher for the metadata channel (`mqtt` feature).
//!
//! Each published message goes to `topic_for(stream)` (default
//! `camtensor/<stream>/objects`). The publisher reconnects with back-off;
//! while the broker is slow or unreachable, messages beyond the metadata
//! queue are dropped (the pipeline never waits). QoS 1/2 acknowledgements
//! are handled within a session; messages in flight when the connection
//! drops are not resent (metadata is live data).

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

use camtensor_core::redact::redact_text;
use camtensor_core::{Error, MqttConfig, Result};

use crate::metadata::{MetadataHub, MetadataReceiver};

trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}

/// Connect (TCP + TLS) and CONNACK timeout.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest a write to the broker may block.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// First reconnect delay; doubled up to [`MAX_BACKOFF`], reset once a
/// session got its CONNACK.
const INITIAL_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(30);
/// Largest packet accepted from the broker (we only expect acks).
const MAX_INCOMING: usize = 64 << 10;

struct Broker {
    host: String,
    port: u16,
    tls: Option<tokio_rustls::TlsConnector>,
}

fn parse_broker(cfg: &MqttConfig) -> Result<Broker> {
    let lower = cfg.broker.to_ascii_lowercase();
    let (tls, rest) = if let Some(r) = lower.strip_prefix("mqtts://") {
        (true, &cfg.broker[cfg.broker.len() - r.len()..])
    } else if let Some(r) = lower.strip_prefix("mqtt://") {
        (false, &cfg.broker[cfg.broker.len() - r.len()..])
    } else {
        return Err(Error::config("mqtt.broker must start with mqtt:// or mqtts://"));
    };
    let hostport = rest.trim_end_matches('/');
    if hostport.contains(['@', '/', '?']) {
        return Err(Error::config(
            "mqtt.broker must be scheme://host[:port]; use mqtt.username/password for credentials",
        ));
    }
    let default_port = if tls { 8883 } else { 1883 };
    let (host, port) = if let Some(v6) = hostport.strip_prefix('[') {
        let (h, rest) =
            v6.split_once(']').ok_or_else(|| Error::config("mqtt.broker: bad IPv6 host"))?;
        let port = match rest.strip_prefix(':') {
            Some(p) => p.parse().map_err(|_| Error::config("mqtt.broker: bad port"))?,
            None => default_port,
        };
        (h.to_string(), port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => {
                (h.to_string(), p.parse().map_err(|_| Error::config("mqtt.broker: bad port"))?)
            }
            None => (hostport.to_string(), default_port),
        }
    };
    if host.is_empty() {
        return Err(Error::config("mqtt.broker has no host"));
    }
    let tls = if tls { Some(tls_connector(cfg)?) } else { None };
    Ok(Broker { host, port, tls })
}

fn tls_connector(cfg: &MqttConfig) -> Result<tokio_rustls::TlsConnector> {
    use rustls_pki_types::CertificateDer;
    use rustls_pki_types::pem::PemObject;
    use tokio_rustls::rustls;
    let mut roots = rustls::RootCertStore::empty();
    for c in rustls_native_certs::load_native_certs().certs {
        let _ = roots.add(c);
    }
    if let Some(path) = &cfg.ca_file {
        let certs = CertificateDer::pem_file_iter(path)
            .map_err(|e| Error::config(format!("mqtt.ca_file {path}: {e}")))?;
        for c in certs {
            let c = c.map_err(|e| Error::config(format!("mqtt.ca_file {path}: {e}")))?;
            roots.add(c).map_err(|e| Error::config(format!("mqtt.ca_file {path}: {e}")))?;
        }
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::config(format!("mqtt tls: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(tokio_rustls::TlsConnector::from(Arc::new(config)))
}

pub(crate) fn start(
    rt: &tokio::runtime::Handle,
    hub: &MetadataHub,
    cfg: MqttConfig,
) -> Result<tokio::task::AbortHandle> {
    cfg.validate()?;
    let broker = parse_broker(&cfg)?;
    let rx = hub.subscribe(None, rt.clone());
    tracing::info!(broker = %redact_text(&cfg.broker), topic = %cfg.topic, "metadata MQTT publisher");
    Ok(rt.spawn(run(rx, cfg, broker)).abort_handle())
}

async fn run(mut rx: MetadataReceiver, cfg: MqttConfig, broker: Broker) {
    let mut backoff = INITIAL_BACKOFF;
    loop {
        let mut connected = false;
        let r = session(&mut rx, &cfg, &broker, &mut connected).await;
        if connected {
            // The broker was reachable: start the back-off over.
            backoff = INITIAL_BACKOFF;
        }
        match r {
            Ok(()) => return, // engine closed
            Err(e) => {
                tracing::warn!(
                    "mqtt {}:{}: {}; reconnecting in {:.1} s",
                    broker.host,
                    broker.port,
                    redact_text(&e.to_string()),
                    backoff.as_secs_f32()
                );
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = next_backoff(backoff);
        // Skip what queued up while disconnected: viewers want live data.
        while let Ok(Some(_)) = rx.try_recv() {}
    }
}

fn next_backoff(b: Duration) -> Duration {
    (b * 2).min(MAX_BACKOFF)
}

async fn connect(broker: &Broker) -> std::io::Result<Box<dyn Io>> {
    let connect = async {
        let tcp = TcpStream::connect((broker.host.as_str(), broker.port)).await?;
        tcp.set_nodelay(true)?;
        let io: Box<dyn Io> = match &broker.tls {
            None => Box::new(tcp),
            Some(c) => {
                let name = rustls_pki_types::ServerName::try_from(broker.host.clone())
                    .map_err(|e| std::io::Error::other(format!("invalid server name: {e}")))?;
                Box::new(c.connect(name, tcp).await?)
            }
        };
        Ok::<_, std::io::Error>(io)
    };
    tokio::time::timeout(CONNECT_TIMEOUT, connect)
        .await
        .map_err(|_| std::io::Error::other("connect timed out"))?
}

/// Writes and flushes one packet (TLS streams buffer until flushed),
/// failing if the broker does not take it within [`WRITE_TIMEOUT`].
async fn send<W: AsyncWrite + Unpin>(wr: &mut W, packet: &[u8]) -> std::io::Result<()> {
    let write = async {
        wr.write_all(packet).await?;
        wr.flush().await
    };
    tokio::time::timeout(WRITE_TIMEOUT, write)
        .await
        .map_err(|_| std::io::Error::other("write to the broker timed out"))?
}

async fn session(
    rx: &mut MetadataReceiver,
    cfg: &MqttConfig,
    broker: &Broker,
    connected: &mut bool,
) -> std::io::Result<()> {
    let io = connect(broker).await?;
    let (rd, mut wr) = tokio::io::split(io);
    let client_id =
        cfg.client_id.clone().unwrap_or_else(|| format!("camtensor-{}", std::process::id()));
    send(&mut wr, &connect_packet(&client_id, cfg)).await?;
    // Packets are parsed on their own task so that `select!` below only
    // waits on cancel-safe channels.
    let (ptx, mut prx) = mpsc::channel::<(u8, Vec<u8>)>(64);
    let reader = tokio::spawn(read_packets(rd, ptx));
    let _guard = AbortOnDrop(reader.abort_handle());
    match tokio::time::timeout(CONNECT_TIMEOUT, prx.recv()).await {
        Ok(Some((0x20, body))) if body.len() >= 2 => {
            if body[1] != 0 {
                return Err(std::io::Error::other(format!(
                    "broker refused the connection: {}",
                    connack_reason(body[1])
                )));
            }
        }
        Ok(_) => return Err(std::io::Error::other("expected CONNACK")),
        Err(_) => return Err(std::io::Error::other("no CONNACK within 10 s")),
    }
    *connected = true;
    tracing::info!("mqtt connected to {}:{}", broker.host, broker.port);
    let keep_alive = Duration::from_secs(cfg.keep_alive_s.max(1));
    let mut ping = tokio::time::interval_at(tokio::time::Instant::now() + keep_alive, keep_alive);
    // Deadline of the outstanding PINGREQ's PINGRESP.
    let mut pong_deadline: Option<tokio::time::Instant> = None;
    let mut pid: u16 = 0;
    loop {
        tokio::select! {
            m = rx.recv() => match m {
                Ok(p) => {
                    let id = if cfg.qos > 0 {
                        pid = pid.checked_add(1).unwrap_or(1);
                        Some(pid)
                    } else {
                        None
                    };
                    let topic = cfg.topic_for(&p.stream);
                    send(&mut wr, &publish_packet(&topic, p.json.as_bytes(), cfg.qos, cfg.retain, id)).await?;
                }
                Err(_) => {
                    let _ = send(&mut wr, &[0xE0, 0x00]).await; // DISCONNECT
                    return Ok(());
                }
            },
            _ = ping.tick() => {
                if pong_deadline.is_none() {
                    send(&mut wr, &[0xC0, 0x00]).await?; // PINGREQ
                    pong_deadline = Some(tokio::time::Instant::now() + pong_timeout(keep_alive));
                }
            }
            _ = sleep_until_opt(pong_deadline) => {
                return Err(std::io::Error::other(format!(
                    "no PINGRESP within {:.1} s",
                    pong_timeout(keep_alive).as_secs_f32()
                )));
            }
            pkt = prx.recv() => match pkt {
                // PUBREC -> PUBREL (QoS 2).
                Some((0x50, body)) if body.len() >= 2 => {
                    send(&mut wr, &[0x62, 0x02, body[0], body[1]]).await?;
                }
                Some((0xD0, _)) => pong_deadline = None,
                // PUBACK, PUBCOMP and anything else: nothing to do.
                Some(_) => {}
                None => return Err(std::io::Error::other("connection closed by broker")),
            },
        }
    }
}

/// How long to wait for a PINGRESP: 1.5 keep-alive intervals.
fn pong_timeout(keep_alive: Duration) -> Duration {
    keep_alive.mul_f32(1.5)
}

/// Sleeps until `deadline`, or forever without one.
async fn sleep_until_opt(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(d) => tokio::time::sleep_until(d).await,
        None => std::future::pending().await,
    }
}

struct AbortOnDrop(tokio::task::AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn connack_reason(rc: u8) -> &'static str {
    match rc {
        1 => "unacceptable protocol version",
        2 => "client id rejected",
        3 => "server unavailable",
        4 => "bad user name or password",
        5 => "not authorized",
        _ => "unknown reason",
    }
}

async fn read_packets(
    mut rd: tokio::io::ReadHalf<Box<dyn Io>>,
    tx: mpsc::Sender<(u8, Vec<u8>)>,
) -> std::io::Result<()> {
    loop {
        let first = rd.read_u8().await?;
        let mut len: usize = 0;
        let mut shift = 0;
        loop {
            let b = rd.read_u8().await?;
            len |= usize::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift > 21 {
                return Err(std::io::Error::other("bad remaining length"));
            }
        }
        if len > MAX_INCOMING {
            return Err(std::io::Error::other(format!("packet of {len} bytes from the broker")));
        }
        let mut body = vec![0u8; len];
        rd.read_exact(&mut body).await?;
        if tx.send((first & 0xf0, body)).await.is_err() {
            return Ok(());
        }
    }
}

fn put_len(out: &mut Vec<u8>, mut n: usize) {
    loop {
        let mut b = (n % 128) as u8;
        n /= 128;
        if n > 0 {
            b |= 0x80;
        }
        out.push(b);
        if n == 0 {
            break;
        }
    }
}

fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    let n = s.len().min(u16::MAX as usize);
    out.extend_from_slice(&(n as u16).to_be_bytes());
    out.extend_from_slice(&s[..n]);
}

fn packet(first: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 5);
    out.push(first);
    put_len(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn connect_packet(client_id: &str, cfg: &MqttConfig) -> Vec<u8> {
    let mut body = Vec::new();
    put_str(&mut body, b"MQTT");
    body.push(4); // protocol level 3.1.1
    let mut flags = 0x02; // clean session
    if cfg.username.is_some() {
        flags |= 0x80;
        if cfg.password.is_some() {
            flags |= 0x40;
        }
    }
    body.push(flags);
    body.extend_from_slice(&(cfg.keep_alive_s.min(65_535) as u16).to_be_bytes());
    put_str(&mut body, client_id.as_bytes());
    if let Some(u) = &cfg.username {
        put_str(&mut body, u.as_bytes());
        if let Some(p) = &cfg.password {
            put_str(&mut body, p.as_bytes());
        }
    }
    packet(0x10, &body)
}

fn publish_packet(topic: &str, payload: &[u8], qos: u8, retain: bool, id: Option<u16>) -> Vec<u8> {
    let mut body = Vec::with_capacity(topic.len() + payload.len() + 4);
    put_str(&mut body, topic.as_bytes());
    if let Some(id) = id {
        body.extend_from_slice(&id.to_be_bytes());
    }
    body.extend_from_slice(payload);
    packet(0x30 | (qos.min(2) << 1) | u8::from(retain), &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding() {
        let mut v = Vec::new();
        put_len(&mut v, 321);
        assert_eq!(v, [0xC1, 0x02]);
        let p = publish_packet("a/b", b"{}", 1, true, Some(7));
        assert_eq!(p, [0x33, 9, 0, 3, b'a', b'/', b'b', 0, 7, b'{', b'}']);
        let cfg = MqttConfig {
            username: Some("u".into()),
            password: Some("p".into()),
            keep_alive_s: 30,
            ..Default::default()
        };
        let c = connect_packet("id", &cfg);
        assert_eq!(&c[..2], &[0x10, 20]);
        assert_eq!(&c[2..12], &[0, 4, b'M', b'Q', b'T', b'T', 4, 0xC2, 0, 30]);
    }

    #[test]
    fn backoff_doubles_and_caps() {
        let mut b = INITIAL_BACKOFF;
        for _ in 0..10 {
            b = next_backoff(b);
        }
        assert_eq!(b, MAX_BACKOFF);
        assert_eq!(pong_timeout(Duration::from_secs(2)), Duration::from_secs(3));
    }

    /// A broker that sends CONNACK and then ignores everything: the
    /// session must notice the missing PINGRESP, and report that it was
    /// connected (so the back-off restarts).
    #[test]
    fn missing_pingresp_ends_the_session() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 256];
                let _ = s.read(&mut buf).await; // CONNECT
                s.write_all(&[0x20, 0x02, 0x00, 0x00]).await.unwrap();
                // Swallow PINGREQs without answering.
                while s.read(&mut buf).await.is_ok_and(|n| n > 0) {}
            });
            let cfg = MqttConfig {
                broker: format!("mqtt://127.0.0.1:{port}"),
                keep_alive_s: 1,
                ..Default::default()
            };
            let broker = parse_broker(&cfg).unwrap();
            let hub = MetadataHub::new(4);
            let mut rx = hub.subscribe(None, tokio::runtime::Handle::current());
            let mut connected = false;
            let t0 = std::time::Instant::now();
            let e = tokio::time::timeout(
                Duration::from_secs(10),
                session(&mut rx, &cfg, &broker, &mut connected),
            )
            .await
            .expect("the session must end")
            .unwrap_err();
            assert!(e.to_string().contains("PINGRESP"), "{e}");
            assert!(connected);
            // First PINGREQ after 1 s, deadline 1.5 s later.
            let took = t0.elapsed();
            assert!(
                took >= Duration::from_millis(2400) && took < Duration::from_secs(6),
                "{took:?}"
            );
        });
    }

    /// Answered PINGREQs keep the session alive.
    #[test]
    fn pingresp_keeps_the_session() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 256];
                let _ = s.read(&mut buf).await; // CONNECT
                s.write_all(&[0x20, 0x02, 0x00, 0x00]).await.unwrap();
                while let Ok(n) = s.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    if buf[..n].windows(2).any(|w| w == [0xC0, 0x00]) {
                        s.write_all(&[0xD0, 0x00]).await.unwrap();
                    }
                }
            });
            let cfg = MqttConfig {
                broker: format!("mqtt://127.0.0.1:{port}"),
                keep_alive_s: 1,
                ..Default::default()
            };
            let broker = parse_broker(&cfg).unwrap();
            let hub = MetadataHub::new(4);
            let mut rx = hub.subscribe(None, tokio::runtime::Handle::current());
            let mut connected = false;
            let r = tokio::time::timeout(
                Duration::from_millis(4500),
                session(&mut rx, &cfg, &broker, &mut connected),
            )
            .await;
            assert!(r.is_err(), "the session ended: {r:?}");
        });
    }

    #[test]
    fn brokers() {
        let b = |s: &str| parse_broker(&MqttConfig { broker: s.into(), ..Default::default() });
        let x = b("mqtt://broker.local").unwrap();
        assert_eq!((x.host.as_str(), x.port, x.tls.is_some()), ("broker.local", 1883, false));
        let x = b("mqtt://[::1]:1884").unwrap();
        assert_eq!((x.host.as_str(), x.port), ("::1", 1884));
        let x = b("mqtts://h:9").unwrap();
        assert_eq!((x.port, x.tls.is_some()), (9, true));
        assert!(b("mqtt://u:p@h").is_err());
        assert!(b("http://h").is_err());
    }
}
