//! RTSPS (RTSP over TLS) for retina, which only speaks plain TCP.
//!
//! Every session gets a private loopback proxy: retina connects to
//! `rtsp://127.0.0.1:<ephemeral>/<token>/<path>` with interleaved TCP
//! transport, and the proxy relays the bytes over a rustls connection to
//! the camera. RTSP messages are parsed on the way (interleaved `$` frames
//! pass through untouched) so that
//!
//! * request URIs are rewritten to the camera's `rtsps://host:port/...`
//!   (some servers check them), and absolute URLs in responses
//!   (`Content-Base`, `Content-Location`, `Location`, `RTP-Info`, SDP
//!   `a=control`) are rewritten back, so retina's URL joining and
//!   `RTP-Info` matching keep working;
//! * authentication happens in the proxy: a Digest response covers the
//!   request URI, which retina would compute over the loopback URL. The
//!   proxy answers `401` challenges itself (Digest or Basic) with the URI
//!   it actually sends, and authorises later requests pre-emptively;
//! * only the session that knows the random `<token>` is relayed (other
//!   local processes cannot borrow the camera connection or credentials).
//!
//! A new proxy (and TLS connection) is created for every reconnect.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::{Buf, Bytes, BytesMut};
use rustls::pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::TlsConnector;
use url::{Host, Position, Url};

use camtensor_core::TlsConfig;

use crate::auth::{AuthState, best_challenge};
use crate::util::random_hex;

/// Default RTSPS port.
const DEFAULT_PORT: u16 = 322;
/// Largest accepted RTSP header block.
const MAX_HEADER: usize = 64 << 10;
/// Largest accepted RTSP body.
const MAX_BODY: usize = 1 << 20;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// A running proxy; dropping it stops it (and closes its connections).
#[derive(Debug)]
pub(crate) struct Shim {
    /// URL to give retina.
    pub local_url: Url,
    error: Arc<Mutex<Option<String>>>,
    task: JoinHandle<()>,
}

impl Shim {
    /// Last TLS/connect error of the proxy, if any.
    pub fn last_error(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Drop for Shim {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// URI mapping between the loopback side and the camera.
#[derive(Debug, Clone)]
struct Rewrite {
    /// `rtsp://127.0.0.1:<port>/<token>`
    local: String,
    /// `rtsps://host[:port]`
    remote: String,
}

/// Index where the authority of `scheme://authority/...` ends.
fn authority_end(uri: &str, start: usize) -> usize {
    uri[start..].find(['/', '?', '#']).map_or(uri.len(), |i| start + i)
}

impl Rewrite {
    /// Loopback URI → camera URI (`None` if it is not ours).
    fn to_remote(&self, uri: &str) -> Option<String> {
        let rest = uri.strip_prefix(&self.local)?;
        (rest.is_empty() || rest.starts_with(['/', '?'])).then(|| format!("{}{rest}", self.remote))
    }

    /// Absolute `rtsp(s)://` URI from the camera → loopback URI (the path
    /// is kept, the authority replaced). Other values are returned as is.
    fn to_local(&self, uri: &str) -> String {
        let t = uri.trim();
        let lower = t.get(..8).unwrap_or(t).to_ascii_lowercase();
        let start = if lower.starts_with("rtsps://") {
            8
        } else if lower.starts_with("rtsp://") {
            7
        } else {
            return uri.to_owned();
        };
        format!("{}{}", self.local, &t[authority_end(t, start)..])
    }

    fn rtp_info(&self, v: &str) -> String {
        v.split(',')
            .map(|stream| {
                stream
                    .split(';')
                    .map(|kv| match kv.trim_start().strip_prefix("url=") {
                        Some(u) => format!("url={}", self.to_local(u)),
                        None => kv.to_owned(),
                    })
                    .collect::<Vec<_>>()
                    .join(";")
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    fn sdp(&self, body: &[u8]) -> Bytes {
        let Ok(text) = std::str::from_utf8(body) else { return Bytes::copy_from_slice(body) };
        let mut out = String::with_capacity(text.len() + 64);
        for line in text.split_inclusive('\n') {
            match line.strip_prefix("a=control:") {
                Some(v) => {
                    let (val, eol) = v.split_at(v.trim_end_matches(['\r', '\n']).len());
                    out.push_str("a=control:");
                    out.push_str(&self.to_local(val));
                    out.push_str(eol);
                }
                None => out.push_str(line),
            }
        }
        Bytes::from(out)
    }
}

/// One RTSP message or interleaved frame.
#[derive(Debug)]
enum Msg {
    Data(Bytes),
    Rtsp(Rtsp),
}

#[derive(Debug, Clone)]
struct Rtsp {
    start: String,
    headers: Vec<(String, String)>,
    body: Bytes,
}

impl Rtsp {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    fn is_response(&self) -> bool {
        self.start.starts_with("RTSP/")
    }

    fn status(&self) -> Option<u16> {
        self.is_response().then(|| self.start.split(' ').nth(1)?.parse().ok()).flatten()
    }

    fn remove(&mut self, name: &str) {
        self.headers.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
    }

    fn set(&mut self, name: &str, value: String) {
        self.remove(name);
        self.headers.push((name.to_owned(), value));
    }

    fn write(&self, out: &mut BytesMut) {
        out.extend_from_slice(self.start.as_bytes());
        out.extend_from_slice(b"\r\n");
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case("Content-Length") {
                continue;
            }
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(b": ");
            out.extend_from_slice(v.as_bytes());
            out.extend_from_slice(b"\r\n");
        }
        if !self.body.is_empty() {
            out.extend_from_slice(format!("Content-Length: {}\r\n", self.body.len()).as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(&self.body);
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Takes the next complete message off `buf`.
fn next_message(buf: &mut BytesMut) -> Result<Option<Msg>, String> {
    while buf.first().is_some_and(|b| *b == b'\r' || *b == b'\n') {
        buf.advance(1);
    }
    if buf.is_empty() {
        return Ok(None);
    }
    if buf[0] == b'$' {
        if buf.len() < 4 {
            return Ok(None);
        }
        let len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
        if buf.len() < 4 + len {
            return Ok(None);
        }
        return Ok(Some(Msg::Data(buf.split_to(4 + len).freeze())));
    }
    let Some(hend) = find(&buf[..buf.len().min(MAX_HEADER + 4)], b"\r\n\r\n") else {
        if buf.len() > MAX_HEADER {
            return Err("RTSP header too large".into());
        }
        return Ok(None);
    };
    let head = String::from_utf8_lossy(&buf[..hend]).into_owned();
    let mut lines = head.split("\r\n");
    let start = lines.next().unwrap_or_default().to_owned();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();
    let len = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("Content-Length"))
        .map(|(_, v)| v.parse::<usize>().map_err(|_| format!("bad Content-Length {v:?}")))
        .transpose()?
        .unwrap_or(0);
    if len > MAX_BODY {
        return Err("RTSP body too large".into());
    }
    if buf.len() < hend + 4 + len {
        return Ok(None);
    }
    let mut all = buf.split_to(hend + 4 + len);
    let body = all.split_off(hend + 4).freeze();
    Ok(Some(Msg::Rtsp(Rtsp { start, headers, body })))
}

/// Starts a proxy for `target` (`rtsps://host[:port]/path`, without
/// credentials).
pub(crate) async fn start(
    target: &Url,
    creds: Option<(String, String)>,
    tls: &TlsConfig,
) -> Result<Shim, String> {
    let config = crate::tls::client_config(tls)?;
    let host = target.host().ok_or_else(|| format!("no host in {target}"))?;
    let server_name = match &host {
        Host::Domain(d) => ServerName::try_from(d.to_string()).map_err(|e| format!("tls: {e}"))?,
        Host::Ipv4(ip) => ServerName::IpAddress((*ip).into()),
        Host::Ipv6(ip) => ServerName::IpAddress((*ip).into()),
    };
    let host = match host {
        Host::Domain(d) => d.to_owned(),
        Host::Ipv4(ip) => ip.to_string(),
        Host::Ipv6(ip) => ip.to_string(),
    };
    let port = target.port().unwrap_or(DEFAULT_PORT);
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).await.map_err(|e| format!("rtsps proxy: {e}"))?;
    let local_port = listener.local_addr().map_err(|e| format!("rtsps proxy: {e}"))?.port();
    let rw = Rewrite {
        local: format!("rtsp://127.0.0.1:{local_port}/{}", random_hex(16)),
        remote: format!("rtsps://{}", &target[Position::BeforeHost..Position::AfterPort]),
    };
    let local_url = Url::parse(&format!("{}{}", rw.local, &target[Position::BeforePath..]))
        .map_err(|e| format!("rtsps proxy url: {e}"))?;
    let error = Arc::new(Mutex::new(None));
    let up = Upstream { connector: TlsConnector::from(config), server_name, host, port };
    let task = tokio::spawn(accept_loop(listener, rw, up, creds, error.clone()));
    Ok(Shim { local_url, error, task })
}

struct Upstream {
    connector: TlsConnector,
    server_name: ServerName<'static>,
    host: String,
    port: u16,
}

async fn accept_loop(
    listener: TcpListener,
    rw: Rewrite,
    up: Upstream,
    creds: Option<(String, String)>,
    error: Arc<Mutex<Option<String>>>,
) {
    let up = Arc::new(up);
    let mut conns = JoinSet::new();
    loop {
        let (sock, peer) = tokio::select! {
            r = listener.accept() => match r {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!("rtsps proxy accept: {e}");
                    continue;
                }
            },
            Some(_) = conns.join_next(), if !conns.is_empty() => continue,
        };
        let (rw, up, creds, error) = (rw.clone(), up.clone(), creds.clone(), error.clone());
        conns.spawn(async move {
            if let Err(e) = serve(sock, &rw, &up, creds, &error).await {
                tracing::debug!("rtsps proxy ({peer}): {e}");
            }
        });
    }
}

fn set_error(error: &Mutex<Option<String>>, e: &str) {
    *error.lock().unwrap_or_else(|p| p.into_inner()) = Some(e.to_owned());
}

/// Reads until one message is complete.
async fn read_message<S: AsyncRead + Unpin>(s: &mut S, buf: &mut BytesMut) -> Result<Msg, String> {
    loop {
        if let Some(m) = next_message(buf)? {
            return Ok(m);
        }
        if s.read_buf(buf).await.map_err(|e| e.to_string())? == 0 {
            return Err("connection closed".into());
        }
    }
}

async fn serve(
    mut client: TcpStream,
    rw: &Rewrite,
    up: &Upstream,
    creds: Option<(String, String)>,
    error: &Mutex<Option<String>>,
) -> Result<(), String> {
    let _ = client.set_nodelay(true);
    let mut cbuf = BytesMut::with_capacity(8 << 10);
    // The first request must carry the session token.
    let first = tokio::time::timeout(CONNECT_TIMEOUT, read_message(&mut client, &mut cbuf))
        .await
        .map_err(|_| "no request".to_owned())??;
    let Msg::Rtsp(first) = first else { return Err("expected an RTSP request".into()) };
    let uri = first.start.split(' ').nth(1).unwrap_or_default();
    if first.is_response() || rw.to_remote(uri).is_none() {
        return Err("request without the session token; closing".into());
    }
    let connect = async {
        let tcp = TcpStream::connect((up.host.as_str(), up.port))
            .await
            .map_err(|e| format!("connect {}:{}: {e}", up.host, up.port))?;
        let _ = tcp.set_nodelay(true);
        up.connector
            .connect(up.server_name.clone(), tcp)
            .await
            .map_err(|e| format!("TLS handshake with {}:{}: {e}", up.host, up.port))
    };
    let mut tls = match tokio::time::timeout(CONNECT_TIMEOUT, connect).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            set_error(error, &e);
            let cseq = first.header("CSeq").unwrap_or("0");
            let resp = format!("RTSP/1.0 502 Bad Gateway\r\nCSeq: {cseq}\r\n\r\n");
            let _ = client.write_all(resp.as_bytes()).await;
            return Err(e);
        }
        Err(_) => {
            let e = format!("connect {}:{}: timed out", up.host, up.port);
            set_error(error, &e);
            return Err(e);
        }
    };
    *error.lock().unwrap_or_else(|p| p.into_inner()) = None;
    let mut relay =
        Relay { rw, auth: creds.map(|(u, p)| AuthState::new(&u, &p)), pending: HashMap::new() };
    let mut out = BytesMut::new();
    relay.client_msg(Msg::Rtsp(first), &mut out);
    relay.drain_client(&mut cbuf, &mut out)?;
    write_out(&mut tls, &mut out).await?;
    let mut ubuf = BytesMut::with_capacity(64 << 10);
    loop {
        tokio::select! {
            r = client.read_buf(&mut cbuf) => {
                if r.map_err(|e| format!("client read: {e}"))? == 0 {
                    break;
                }
                relay.drain_client(&mut cbuf, &mut out)?;
                write_out(&mut tls, &mut out).await?;
            }
            r = tls.read_buf(&mut ubuf) => {
                if r.map_err(|e| format!("server read: {e}"))? == 0 {
                    break;
                }
                let mut back = BytesMut::new();
                relay.drain_server(&mut ubuf, &mut back, &mut out)?;
                write_out(&mut client, &mut back).await?;
                write_out(&mut tls, &mut out).await?;
            }
        }
    }
    let _ = tls.shutdown().await;
    Ok(())
}

async fn write_out<S: AsyncWrite + Unpin>(s: &mut S, out: &mut BytesMut) -> Result<(), String> {
    if !out.is_empty() {
        s.write_all(out).await.map_err(|e| format!("write: {e}"))?;
        out.clear();
        // tokio-rustls may keep encrypted records buffered until flushed.
        s.flush().await.map_err(|e| format!("flush: {e}"))?;
    }
    Ok(())
}

/// Per-connection rewriting and authentication state.
struct Relay<'a> {
    rw: &'a Rewrite,
    auth: Option<AuthState>,
    /// Requests sent upstream, by CSeq, for re-sending after a 401;
    /// `true` once re-sent.
    pending: HashMap<String, (Rtsp, bool)>,
}

impl Relay<'_> {
    fn drain_client(&mut self, buf: &mut BytesMut, up: &mut BytesMut) -> Result<(), String> {
        while let Some(m) = next_message(buf)? {
            self.client_msg(m, up);
        }
        Ok(())
    }

    fn client_msg(&mut self, m: Msg, up: &mut BytesMut) {
        match m {
            Msg::Data(d) => up.extend_from_slice(&d),
            Msg::Rtsp(r) if r.is_response() => r.write(up),
            Msg::Rtsp(mut r) => {
                let mut parts = r.start.splitn(3, ' ');
                let (method, uri, ver) = (
                    parts.next().unwrap_or_default().to_owned(),
                    parts.next().unwrap_or_default().to_owned(),
                    parts.next().unwrap_or("RTSP/1.0").to_owned(),
                );
                let uri = self.rw.to_remote(&uri).unwrap_or(uri);
                r.start = format!("{method} {uri} {ver}");
                r.remove("Authorization");
                if let Some(cseq) = r.header("CSeq").map(str::to_owned) {
                    self.pending.insert(cseq, (r.clone(), false));
                }
                self.authorize(&mut r);
                r.write(up);
            }
        }
    }

    fn authorize(&mut self, r: &mut Rtsp) {
        let Some(a) = self.auth.as_mut().filter(|a| a.has_challenge()) else { return };
        let mut parts = r.start.split(' ');
        let (method, uri) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
        if let Some(h) = a.authorization(method, uri) {
            r.set("Authorization", h);
        }
    }

    /// Handles messages from the camera: responses go to `back` (rewritten),
    /// re-sent requests to `up`.
    fn drain_server(
        &mut self,
        buf: &mut BytesMut,
        back: &mut BytesMut,
        up: &mut BytesMut,
    ) -> Result<(), String> {
        while let Some(m) = next_message(buf)? {
            match m {
                Msg::Data(d) => back.extend_from_slice(&d),
                Msg::Rtsp(r) if !r.is_response() => r.write(back),
                Msg::Rtsp(mut r) => {
                    let cseq = r.header("CSeq").map(str::to_owned);
                    if r.status() == Some(401)
                        && let Some(cseq) = &cseq
                        && let Some(a) = self.auth.as_mut()
                        && let Some((req, resent)) = self.pending.get_mut(cseq)
                        && !*resent
                        && let Some(ch) = best_challenge(
                            r.headers
                                .iter()
                                .filter(|(k, _)| k.eq_ignore_ascii_case("WWW-Authenticate"))
                                .map(|(_, v)| v.as_str()),
                        )
                    {
                        a.set_challenge(ch);
                        *resent = true;
                        let mut again = req.clone();
                        self.authorize(&mut again);
                        again.write(up);
                        continue;
                    }
                    if let Some(c) = &cseq {
                        self.pending.remove(c);
                    }
                    self.rewrite_response(&mut r);
                    r.write(back);
                }
            }
        }
        Ok(())
    }

    fn rewrite_response(&self, r: &mut Rtsp) {
        for (k, v) in r.headers.iter_mut() {
            if ["Content-Base", "Content-Location", "Location"]
                .iter()
                .any(|h| k.eq_ignore_ascii_case(h))
            {
                *v = self.rw.to_local(v);
            } else if k.eq_ignore_ascii_case("RTP-Info") {
                *v = self.rw.rtp_info(v);
            }
        }
        if r.header("Content-Type")
            .is_some_and(|t| t.to_ascii_lowercase().starts_with("application/sdp"))
        {
            r.body = self.rw.sdp(&r.body);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rw() -> Rewrite {
        Rewrite { local: "rtsp://127.0.0.1:5000/tok".into(), remote: "rtsps://cam:322".into() }
    }

    #[test]
    fn uri_rewriting() {
        let rw = rw();
        assert_eq!(
            rw.to_remote("rtsp://127.0.0.1:5000/tok/live/ch1").unwrap(),
            "rtsps://cam:322/live/ch1"
        );
        assert_eq!(rw.to_remote("rtsp://127.0.0.1:5000/tok?x=1").unwrap(), "rtsps://cam:322?x=1");
        assert!(rw.to_remote("rtsp://127.0.0.1:5000/tokX/live").is_none());
        assert!(rw.to_remote("rtsp://127.0.0.1:5000/other").is_none());
        assert_eq!(rw.to_local("rtsps://cam:322/live/ch1/"), "rtsp://127.0.0.1:5000/tok/live/ch1/");
        assert_eq!(
            rw.to_local("RTSP://10.0.0.1/live/trackID=1"),
            "rtsp://127.0.0.1:5000/tok/live/trackID=1"
        );
        assert_eq!(rw.to_local("trackID=1"), "trackID=1");
        assert_eq!(
            rw.rtp_info("url=rtsps://cam:322/s/trackID=0;seq=1;rtptime=2,url=rtsps://cam:322/s/trackID=1;seq=3"),
            "url=rtsp://127.0.0.1:5000/tok/s/trackID=0;seq=1;rtptime=2,url=rtsp://127.0.0.1:5000/tok/s/trackID=1;seq=3"
        );
        let sdp = rw.sdp(b"v=0\r\na=control:rtsps://cam:322/s/\r\nm=video 0 RTP/AVP 96\r\na=control:trackID=0\r\n");
        assert_eq!(
            &sdp[..],
            b"v=0\r\na=control:rtsp://127.0.0.1:5000/tok/s/\r\nm=video 0 RTP/AVP 96\r\na=control:trackID=0\r\n"
        );
    }

    #[test]
    fn framing() {
        let mut b = BytesMut::from(&b"$\x00\x00\x03abc\r\nRTSP/1.0 200 OK\r\nCSeq: 2\r\nContent-Length: 4\r\n\r\nbody$\x01"[..]);
        assert!(
            matches!(next_message(&mut b).unwrap(), Some(Msg::Data(d)) if &d[..] == b"$\x00\x00\x03abc")
        );
        let Some(Msg::Rtsp(r)) = next_message(&mut b).unwrap() else { panic!() };
        assert_eq!(
            (r.status(), r.header("cseq"), &r.body[..]),
            (Some(200), Some("2"), &b"body"[..])
        );
        assert!(next_message(&mut b).unwrap().is_none());
        assert_eq!(&b[..], b"$\x01");
        let mut big = BytesMut::from(&vec![b'A'; MAX_HEADER + 10][..]);
        assert!(next_message(&mut big).is_err());
    }

    #[test]
    fn malformed_messages_do_not_panic() {
        let rw = rw();
        for bad in [
            &b"RTSP/1.0 200 OK\r\nContent-Length: 18446744073709551616\r\n\r\n"[..],
            b"RTSP/1.0 200 OK\r\nContent-Length: -1\r\n\r\n",
            b"RTSP/1.0 200 OK\r\nContent-Length: 2000000\r\n\r\n",
        ] {
            assert!(next_message(&mut BytesMut::from(bad)).is_err());
        }
        let tokens: [&[u8]; 18] = [
            b"RTSP/1.0 ",
            b"401 ",
            b"200 OK",
            b"\r\n",
            b"CSeq: 1",
            b"Content-Length: 3",
            b"Content-Type: application/sdp",
            b"a=control:rtsps://\xc3\xa9",
            b"WWW-Authenticate: Digest nonce=\"",
            b"RTP-Info: url=RTSPS://",
            b"Content-Base: rtsp:",
            b"$",
            b"\x00\xff",
            b":",
            b" ",
            b"DESCRIBE ",
            b"rtsp://127.0.0.1:5000/tok",
            b"\xc3",
        ];
        let mut x = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..5_000 {
            let mut doc = Vec::new();
            for _ in 0..(x % 30) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                doc.extend_from_slice(tokens[(x % tokens.len() as u64) as usize]);
            }
            let mut relay =
                Relay { rw: &rw, auth: Some(AuthState::new("u", "p")), pending: HashMap::new() };
            let (mut back, mut up) = (BytesMut::new(), BytesMut::new());
            let _ = relay.drain_client(&mut BytesMut::from(&doc[..]), &mut up);
            let _ = relay.drain_server(&mut BytesMut::from(&doc[..]), &mut back, &mut up);
        }
    }

    /// A writer that only counts flushes.
    struct FlushCounter(usize, Vec<u8>);

    impl AsyncWrite for FlushCounter {
        fn poll_write(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            self.1.extend_from_slice(buf);
            std::task::Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(
            mut self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            self.0 += 1;
            std::task::Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn write_out_flushes() {
        let mut w = FlushCounter(0, Vec::new());
        let mut out = BytesMut::from(&b"OPTIONS * RTSP/1.0\r\n\r\n"[..]);
        write_out(&mut w, &mut out).await.unwrap();
        assert_eq!((w.0, w.1.len(), out.len()), (1, 22, 0));
        write_out(&mut w, &mut out).await.unwrap();
        assert_eq!(w.0, 1, "nothing to write, nothing to flush");
    }

    #[test]
    fn relay_authenticates_and_rewrites() {
        let rw = rw();
        let mut relay =
            Relay { rw: &rw, auth: Some(AuthState::new("u", "p")), pending: HashMap::new() };
        let mut up = BytesMut::new();
        let mut cbuf = BytesMut::from(
            &b"DESCRIBE rtsp://127.0.0.1:5000/tok/live RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n"[..],
        );
        relay.drain_client(&mut cbuf, &mut up).unwrap();
        let sent = String::from_utf8(up.split().to_vec()).unwrap();
        assert!(sent.starts_with("DESCRIBE rtsps://cam:322/live RTSP/1.0\r\n"), "{sent}");
        assert!(!sent.contains("Authorization"));
        // 401 -> the proxy re-sends with Digest over the camera URI.
        let mut sbuf = BytesMut::from(
            &b"RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\nWWW-Authenticate: Digest realm=\"r\", nonce=\"n\"\r\n\r\n"[..],
        );
        let mut back = BytesMut::new();
        relay.drain_server(&mut sbuf, &mut back, &mut up).unwrap();
        assert!(back.is_empty());
        let resent = String::from_utf8(up.split().to_vec()).unwrap();
        assert!(resent.contains("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"rtsps://cam:322/live\""), "{resent}");
        // Success: Content-Base and SDP are rewritten, Content-Length fixed.
        let sdp = "v=0\r\na=control:rtsps://cam:322/live/\r\n";
        let mut sbuf = BytesMut::from(
            format!("RTSP/1.0 200 OK\r\nCSeq: 1\r\nContent-Base: rtsps://cam:322/live/\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\n\r\n{sdp}", sdp.len()).as_bytes(),
        );
        relay.drain_server(&mut sbuf, &mut back, &mut up).unwrap();
        let mut back2 = back.clone();
        let Some(Msg::Rtsp(r)) = next_message(&mut back2).unwrap() else { panic!() };
        assert_eq!(r.header("Content-Base"), Some("rtsp://127.0.0.1:5000/tok/live/"));
        assert_eq!(&r.body[..], b"v=0\r\na=control:rtsp://127.0.0.1:5000/tok/live/\r\n");
        assert!(relay.pending.is_empty());
        // Following requests are authorised pre-emptively (nc=2 without qop
        // is just the same nonce).
        let mut cbuf = BytesMut::from(
            &b"SETUP rtsp://127.0.0.1:5000/tok/live/trackID=0 RTSP/1.0\r\nCSeq: 2\r\n\r\n"[..],
        );
        relay.drain_client(&mut cbuf, &mut up).unwrap();
        let s = String::from_utf8(up.split().to_vec()).unwrap();
        assert!(s.contains("uri=\"rtsps://cam:322/live/trackID=0\""), "{s}");
        // A second 401 for the same request is passed through.
        let mut sbuf = BytesMut::from(
            &b"RTSP/1.0 401 Unauthorized\r\nCSeq: 2\r\nWWW-Authenticate: Basic realm=\"r\"\r\n\r\n"
                [..],
        );
        let mut back = BytesMut::new();
        relay.drain_server(&mut sbuf, &mut back, &mut up).unwrap();
        assert!(!up.is_empty() && back.is_empty());
        let mut sbuf = BytesMut::from(
            &b"RTSP/1.0 401 Unauthorized\r\nCSeq: 2\r\nWWW-Authenticate: Basic realm=\"r\"\r\n\r\n"
                [..],
        );
        relay.drain_server(&mut sbuf, &mut back, &mut up).unwrap();
        assert!(String::from_utf8_lossy(&back).starts_with("RTSP/1.0 401"));
    }
}
