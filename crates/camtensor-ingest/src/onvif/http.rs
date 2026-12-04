//! A minimal HTTP/1.1 client for SOAP requests: one `POST` per connection
//! (`Connection: close`), `Content-Length`, chunked or close-delimited
//! bodies. Plain `http://` only.

use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use url::{Host, Url};

/// Largest accepted response (headers + body).
const MAX_RESPONSE: usize = 4 << 20;

#[derive(Debug, Clone)]
pub(crate) struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn headers_named<'a, 'n>(
        &'a self,
        name: &'n str,
    ) -> impl Iterator<Item = &'a str> + use<'a, 'n> {
        self.headers
            .iter()
            .filter(move |(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers_named(name).next()
    }
}

/// The request target (`/path?query`) of a URL.
pub(crate) fn request_target(url: &Url) -> String {
    let mut t = url.path().to_owned();
    if t.is_empty() {
        t.push('/');
    }
    if let Some(q) = url.query() {
        t.push('?');
        t.push_str(q);
    }
    t
}

/// Sends `POST url` and returns the response.
pub(crate) async fn post(
    url: &Url,
    headers: &[(&str, String)],
    body: &[u8],
    timeout: Duration,
) -> Result<HttpResponse, String> {
    match tokio::time::timeout(timeout, post_inner(url, headers, body)).await {
        Ok(r) => r,
        Err(_) => Err(format!("{url}: timed out after {:.1} s", timeout.as_secs_f32())),
    }
}

async fn post_inner(
    url: &Url,
    headers: &[(&str, String)],
    body: &[u8],
) -> Result<HttpResponse, String> {
    if url.scheme() != "http" {
        return Err(format!("{url}: only http:// ONVIF endpoints are supported"));
    }
    let port = url.port_or_known_default().unwrap_or(80);
    let mut stream = match url.host() {
        Some(Host::Domain(h)) => TcpStream::connect((h, port)).await,
        Some(Host::Ipv4(ip)) => TcpStream::connect((ip, port)).await,
        Some(Host::Ipv6(ip)) => TcpStream::connect((ip, port)).await,
        None => return Err(format!("{url}: no host")),
    }
    .map_err(|e| format!("{url}: connect: {e}"))?;
    let _ = stream.set_nodelay(true);
    let host_hdr = match url.port() {
        Some(p) => format!("{}:{p}", url.host_str().unwrap_or_default()),
        None => url.host_str().unwrap_or_default().to_owned(),
    };
    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: camtensor/{}\r\nContent-Length: {}\r\nConnection: close\r\n",
        request_target(url),
        env!("CARGO_PKG_VERSION"),
        body.len()
    );
    for (k, v) in headers {
        req.push_str(k);
        req.push_str(": ");
        req.push_str(v);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    let mut out = req.into_bytes();
    out.extend_from_slice(body);
    stream.write_all(&out).await.map_err(|e| format!("{url}: write: {e}"))?;

    let mut buf = Vec::with_capacity(16 << 10);
    loop {
        if let Some(r) = parse_response(&buf, false)? {
            return Ok(r);
        }
        if buf.len() > MAX_RESPONSE {
            return Err(format!("{url}: response too large"));
        }
        let mut chunk = [0u8; 16 << 10];
        let n = stream.read(&mut chunk).await.map_err(|e| format!("{url}: read: {e}"))?;
        if n == 0 {
            return parse_response(&buf, true)?
                .ok_or_else(|| format!("{url}: connection closed before a complete response"));
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Parses a complete response from `buf`; `Ok(None)` if more data is
/// needed. `eof`: the connection was closed (ends close-delimited bodies).
pub(crate) fn parse_response(buf: &[u8], eof: bool) -> Result<Option<HttpResponse>, String> {
    let Some(hend) = find(buf, b"\r\n\r\n") else {
        return Ok(None);
    };
    let head = std::str::from_utf8(&buf[..hend]).map_err(|_| "non-UTF-8 HTTP header")?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or_default();
    if !version.starts_with("HTTP/") {
        return Err(format!("not an HTTP response: {status_line:?}"));
    }
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad status line {status_line:?}"))?;
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();
    let mut resp = HttpResponse { status, headers, body: Vec::new() };
    let rest = &buf[hend + 4..];
    let chunked = resp
        .header("Transfer-Encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    if chunked {
        let mut body = Vec::new();
        let mut p = 0;
        loop {
            let Some(le) = find(&rest[p..], b"\r\n") else { return Ok(None) };
            let size_s = std::str::from_utf8(&rest[p..p + le]).map_err(|_| "bad chunk size")?;
            let size_s = size_s.split(';').next().unwrap_or_default().trim();
            if size_s.is_empty()
                || size_s.len() > 16
                || !size_s.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(format!("bad chunk size {size_s:?}"));
            }
            let size = usize::from_str_radix(size_s, 16)
                .map_err(|_| format!("bad chunk size {size_s:?}"))?;
            if size > MAX_RESPONSE || body.len() + size > MAX_RESPONSE {
                return Err("chunked response too large".into());
            }
            p += le + 2;
            if size == 0 {
                // Trailers are ignored; the body is complete.
                resp.body = body;
                return Ok(Some(resp));
            }
            // `size` is bounded above, so this cannot overflow.
            let end = p + size;
            let Some(crlf) = rest.get(end..end + 2) else { return Ok(None) };
            if crlf != b"\r\n" {
                return Err("bad chunk terminator".into());
            }
            body.extend_from_slice(&rest[p..end]);
            p = end + 2;
        }
    }
    if let Some(len) = resp.header("Content-Length") {
        let len: usize = len.parse().map_err(|_| format!("bad Content-Length {len:?}"))?;
        if len > MAX_RESPONSE {
            return Err(format!("Content-Length {len} too large"));
        }
        if rest.len() < len {
            return Ok(None);
        }
        resp.body = rest[..len].to_vec();
        return Ok(Some(resp));
    }
    if status == 204 || status == 304 || (100..200).contains(&status) {
        return Ok(Some(resp));
    }
    if eof {
        resp.body = rest.to_vec();
        return Ok(Some(resp));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_length_chunked_and_eof() {
        let r = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nX: y\r\n\r\nhello";
        assert!(parse_response(&r[..r.len() - 1], false).unwrap().is_none());
        let resp = parse_response(r, false).unwrap().unwrap();
        assert_eq!((resp.status, resp.body.as_slice()), (200, &b"hello"[..]));
        assert_eq!(resp.header("x"), Some("y"));

        let c = b"HTTP/1.1 401 Unauthorized\r\nTransfer-Encoding: chunked\r\n\r\n4;ext\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        assert!(parse_response(&c[..40], false).unwrap().is_none());
        let resp = parse_response(c, false).unwrap().unwrap();
        assert_eq!((resp.status, resp.body.as_slice()), (401, &b"Wikipedia"[..]));

        let e = b"HTTP/1.0 200 OK\r\n\r\nuntil close";
        assert!(parse_response(e, false).unwrap().is_none());
        assert_eq!(parse_response(e, true).unwrap().unwrap().body, b"until close");
        assert!(parse_response(b"SIP/2.0 200 OK\r\n\r\n", true).is_err());
        let u = Url::parse("http://h:8080/onvif/device_service?a=1").unwrap();
        assert_eq!(request_target(&u), "/onvif/device_service?a=1");
    }

    #[test]
    fn malicious_responses_do_not_panic() {
        let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        // Chunk sizes that used to overflow `p + size + 2`.
        for size in ["ffffffffffffffff", "fffffffffffffffe", "fffffffffffffffd", "7fffffffffffffff"]
        {
            let r = format!("{head}{size}\r\nabc\r\n0\r\n\r\n");
            assert!(parse_response(r.as_bytes(), false).is_err(), "{size}");
            assert!(parse_response(r.as_bytes(), true).is_err(), "{size}");
        }
        for bad in ["1ffffffffffffffff", "", "zz", "-1", "+5", " ", "0x10"] {
            let r = format!("{head}{bad}\r\nabc\r\n0\r\n\r\n");
            assert!(parse_response(r.as_bytes(), true).is_err(), "{bad:?}");
        }
        // Larger than the response limit, or too large in total.
        let r = format!("{head}{:x}\r\n", MAX_RESPONSE + 1);
        assert!(parse_response(r.as_bytes(), false).is_err());
        let big = format!("{:x}", MAX_RESPONSE / 2 + 1);
        let mut r = format!("{head}{big}\r\n").into_bytes();
        r.extend(std::iter::repeat_n(b'a', MAX_RESPONSE / 2 + 1));
        r.extend_from_slice(format!("\r\n{big}\r\n").as_bytes());
        assert!(parse_response(&r, false).is_err());
        // Missing CRLF after the chunk data.
        let r = format!("{head}3\r\nabcXY0\r\n\r\n");
        assert!(parse_response(r.as_bytes(), true).is_err());
        // Truncated bodies need more data and never panic.
        let full = format!("{head}4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n");
        for n in 0..full.len() {
            let _ = parse_response(&full.as_bytes()[..n], false);
            let _ = parse_response(&full.as_bytes()[..n], true);
        }
        // Huge or malformed Content-Length.
        for cl in ["18446744073709551615", "99999999999999999999999", "-1", "1e3", ""] {
            let r = format!("HTTP/1.1 200 OK\r\nContent-Length: {cl}\r\n\r\nabc");
            assert!(parse_response(r.as_bytes(), true).is_err(), "{cl:?}");
        }
        let r = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\nabc", MAX_RESPONSE + 1);
        assert!(parse_response(r.as_bytes(), false).is_err());
        // Garbage status lines and binary headers.
        for bad in [
            &b"HTTP/1.1\r\n\r\n"[..],
            b"HTTP/1.1 99999 x\r\n\r\n",
            b"\xff\xfe\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX\xff: y\r\n\r\n",
            b"\r\n\r\n",
        ] {
            assert!(parse_response(bad, true).is_err());
        }
        // Pseudo-random inputs.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let alphabet = b"HTP/1. 0234589afxX\r\n:;-Transfer-Encoding: chunkedContent-Length\xff";
        for _ in 0..20_000 {
            let len = (x % 96) as usize;
            let mut doc = b"HTTP/1.1 200 OK\r\n".to_vec();
            for _ in 0..len {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                doc.push(alphabet[(x % alphabet.len() as u64) as usize]);
            }
            let _ = parse_response(&doc, false);
            let _ = parse_response(&doc, true);
        }
    }
}
