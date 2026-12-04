//! Bearer-token helpers shared by the service, the in-process metadata
//! server and the data plane.

use crate::{Error, Result};

/// Compares two secrets in time independent of where they differ (the
/// length is not hidden; tokens should have a fixed, public length).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0xff);
        diff |= u64::from(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// `true` if `given` matches `expected` (constant time).
pub fn token_matches(expected: &str, given: Option<&str>) -> bool {
    match given {
        Some(g) => constant_time_eq(expected.as_bytes(), g.as_bytes()),
        None => false,
    }
}

/// Extracts the token of an `Authorization: Bearer <token>` header value.
pub fn bearer_token(header: &str) -> Option<&str> {
    let (scheme, rest) = header.trim().split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| rest.trim()).filter(|t| !t.is_empty())
}

/// Value of `name` in a URL query string (`a=1&access_token=x`),
/// percent-decoded.
pub fn query_param(query: &str, name: &str) -> Option<String> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        (k == name).then(|| percent_decode(v))
    })
}

/// Minimal `application/x-www-form-urlencoded` value decoder.
pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = |c: u8| (c as char).to_digit(16);
                match (hex(b[i + 1]), hex(b[i + 2])) {
                    (Some(h), Some(l)) => {
                        out.push((h * 16 + l) as u8);
                        i += 2;
                    }
                    _ => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Validates a token read from a file or the environment: printable ASCII,
/// no whitespace, at least 16 characters.
pub fn validate_token(token: &str) -> Result<()> {
    if token.len() < 16 {
        return Err(Error::config("token must have at least 16 characters"));
    }
    if !token.bytes().all(|c| c.is_ascii_graphic()) {
        return Err(Error::config("token must be printable ASCII without spaces"));
    }
    Ok(())
}

/// Reads a token file (surrounding whitespace and a trailing newline are
/// ignored) and validates it.
pub fn read_token_file(path: impl AsRef<std::path::Path>) -> Result<String> {
    let p = path.as_ref();
    let s = std::fs::read_to_string(p)
        .map_err(|e| Error::config(format!("cannot read token file {}: {e}", p.display())))?;
    let t = s.trim().to_string();
    validate_token(&t)?;
    Ok(t)
}

/// `true` if `addr` (`host:port`, `[v6]:port` or an IP) only accepts local
/// connections.
pub fn is_loopback(addr: &std::net::SocketAddr) -> bool {
    addr.ip().is_loopback()
}

/// Host of an authority (`host`, `host:port`, `[v6]`, `[v6]:port`),
/// lower-cased, without brackets.
fn authority_host(authority: &str) -> String {
    let a = authority.trim();
    let host = if let Some(v6) = a.strip_prefix('[') {
        v6.split(']').next().unwrap_or_default()
    } else if a.matches(':').count() > 1 {
        a // bare IPv6 without a port
    } else {
        a.split(':').next().unwrap_or_default()
    };
    host.trim_end_matches('.').to_ascii_lowercase()
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.to_canonical().is_loopback())
}

/// Checks a request to a server that has **no token** against attacks
/// through the user's browser:
///
/// * DNS rebinding: the `Host` header must be an IP address or a loopback
///   name (`localhost`, `*.localhost`), not a name an attacker could point
///   at this machine.
/// * Cross-site requests: an `Origin` header, when present, must be a
///   loopback origin or the same origin as `Host`.
///
/// Requests without these headers (non-browser clients) pass. Returns why a
/// request is refused.
pub fn check_unauthenticated_request(
    host: Option<&str>,
    origin: Option<&str>,
) -> std::result::Result<(), &'static str> {
    if let Some(h) = host {
        let name = authority_host(h);
        if name.parse::<std::net::IpAddr>().is_err() && !is_loopback_host(&name) {
            return Err("host name not allowed without a token (use an IP address or set a token)");
        }
    }
    if let Some(o) = origin {
        let o = o.trim();
        let Some((scheme, authority)) = o.split_once("://") else {
            return Err("cross-origin request refused without a token");
        };
        let authority = authority.trim_end_matches('/');
        let same_origin = host.is_some_and(|h| h.trim().eq_ignore_ascii_case(authority));
        let web = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
        if !(web && (same_origin || is_loopback_host(&authority_host(authority)))) {
            return Err("cross-origin request refused without a token");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unauthenticated_browser_requests() {
        let ok = |h: Option<&str>, o: Option<&str>| check_unauthenticated_request(h, o).is_ok();
        // Non-browser clients.
        assert!(ok(None, None));
        assert!(ok(Some("127.0.0.1:7070"), None));
        assert!(ok(Some("[::1]:7070"), None));
        assert!(ok(Some("localhost:7070"), None));
        assert!(ok(Some("LOCALHOST."), None));
        assert!(ok(Some("app.localhost"), None));
        assert!(ok(Some("192.168.1.5:7070"), None)); // --insecure on the LAN, by IP
        // DNS rebinding: a name that resolves to us.
        assert!(!ok(Some("evil.example:7070"), None));
        assert!(!ok(Some("localhost.evil.example"), None));
        assert!(!ok(Some("127.0.0.1.nip.io"), None));
        // Origins.
        assert!(ok(Some("127.0.0.1:7070"), Some("http://127.0.0.1:7070")));
        assert!(ok(Some("127.0.0.1:7070"), Some("http://localhost:3000")));
        assert!(ok(Some("127.0.0.1:7070"), Some("https://[::1]:8443")));
        assert!(ok(Some("192.168.1.5:7070"), Some("http://192.168.1.5:7070")));
        assert!(!ok(Some("127.0.0.1:7070"), Some("https://evil.example")));
        assert!(!ok(Some("127.0.0.1:7070"), Some("null")));
        assert!(!ok(Some("127.0.0.1:7070"), Some("http://192.168.1.9")));
        assert!(!ok(Some("127.0.0.1:7070"), Some("file://localhost")));
        assert!(!ok(None, Some("https://evil.example")));
    }

    #[test]
    fn compare() {
        assert!(constant_time_eq(b"abcdef", b"abcdef"));
        assert!(!constant_time_eq(b"abcdef", b"abcdeg"));
        assert!(!constant_time_eq(b"abc", b"abcdef"));
        assert!(!constant_time_eq(b"", b"\xff"));
        assert!(constant_time_eq(b"", b""));
        assert!(token_matches("t", Some("t")) && !token_matches("t", None));
    }

    #[test]
    fn headers_and_queries() {
        assert_eq!(bearer_token("Bearer abc"), Some("abc"));
        assert_eq!(bearer_token("bearer  abc "), Some("abc"));
        assert_eq!(bearer_token("Basic abc"), None);
        assert_eq!(bearer_token("Bearer "), None);
        assert_eq!(query_param("a=1&access_token=x%2By&b", "access_token").as_deref(), Some("x+y"));
        assert_eq!(query_param("a=1", "access_token"), None);
        assert_eq!(percent_decode("a%2"), "a%2");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert!(validate_token("0123456789abcdef").is_ok());
        assert!(validate_token("short").is_err());
        assert!(validate_token("0123456789 abcdef").is_err());
    }
}
