//! HTTP/RTSP authentication (RFC 7617 Basic, RFC 7616 Digest with MD5,
//! MD5-sess and SHA-256, `qop=auth`), shared by the ONVIF SOAP client and
//! the RTSPS proxy.

use base64::Engine as _;
use md5::Md5;
use sha2::{Digest as _, Sha256};

use crate::util::random_hex;

/// A server challenge (`WWW-Authenticate`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Challenge {
    Basic,
    Digest(DigestChallenge),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DigestChallenge {
    pub realm: String,
    pub nonce: String,
    pub opaque: Option<String>,
    pub algorithm: Algorithm,
    /// `qop=auth` offered (`auth-int` alone is not supported).
    pub qop_auth: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Algorithm {
    Md5,
    Md5Sess,
    Sha256,
    Sha256Sess,
}

impl Algorithm {
    fn name(self) -> &'static str {
        match self {
            Algorithm::Md5 => "MD5",
            Algorithm::Md5Sess => "MD5-sess",
            Algorithm::Sha256 => "SHA-256",
            Algorithm::Sha256Sess => "SHA-256-sess",
        }
    }

    fn hash(self, data: &str) -> String {
        match self {
            Algorithm::Md5 | Algorithm::Md5Sess => hex(&Md5::digest(data.as_bytes())),
            Algorithm::Sha256 | Algorithm::Sha256Sess => hex(&Sha256::digest(data.as_bytes())),
        }
    }

    fn sess(self) -> bool {
        matches!(self, Algorithm::Md5Sess | Algorithm::Sha256Sess)
    }
}

pub(crate) fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    b.iter().fold(String::with_capacity(b.len() * 2), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    })
}

/// Splits `k=v, k="v, w"` parameters (quoted values may contain commas and
/// `\"` escapes).
fn parse_params(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && (b[i] == b',' || b[i].is_ascii_whitespace()) {
            i += 1;
        }
        let ks = i;
        while i < b.len() && b[i] != b'=' && b[i] != b',' {
            i += 1;
        }
        let key = s[ks..i].trim().to_ascii_lowercase();
        if i >= b.len() || b[i] == b',' {
            if !key.is_empty() {
                out.push((key, String::new()));
            }
            continue;
        }
        i += 1; // '='
        while i < b.len() && b[i] == b' ' {
            i += 1;
        }
        let mut val = String::new();
        if i < b.len() && b[i] == b'"' {
            i += 1;
            let mut vb = Vec::new();
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                }
                vb.push(b[i]);
                i += 1;
            }
            i += 1; // closing quote
            val = String::from_utf8_lossy(&vb).into_owned();
        } else {
            let vs = i;
            while i < b.len() && b[i] != b',' {
                i += 1;
            }
            val.push_str(s[vs..i].trim());
        }
        out.push((key, val));
    }
    out
}

/// Parses one `WWW-Authenticate` header value.
pub(crate) fn parse_challenge(value: &str) -> Option<Challenge> {
    let value = value.trim();
    let (scheme, rest) = value.split_once(' ').unwrap_or((value, ""));
    if scheme.eq_ignore_ascii_case("basic") {
        return Some(Challenge::Basic);
    }
    if !scheme.eq_ignore_ascii_case("digest") {
        return None;
    }
    let params = parse_params(rest);
    let get = |k: &str| params.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let algorithm = match get("algorithm").map(|a| a.to_ascii_uppercase()).as_deref() {
        None | Some("MD5") => Algorithm::Md5,
        Some("MD5-SESS") => Algorithm::Md5Sess,
        Some("SHA-256") => Algorithm::Sha256,
        Some("SHA-256-SESS") => Algorithm::Sha256Sess,
        Some(_) => return None,
    };
    let qop = get("qop");
    let qop_auth = qop.as_deref().is_some_and(|q| q.split(',').any(|t| t.trim() == "auth"));
    if qop.is_some() && !qop_auth {
        return None; // auth-int only
    }
    Some(Challenge::Digest(DigestChallenge {
        realm: get("realm").unwrap_or_default(),
        nonce: get("nonce")?,
        opaque: get("opaque"),
        algorithm,
        qop_auth,
    }))
}

/// Picks the strongest supported challenge among several headers.
pub(crate) fn best_challenge<'a>(values: impl Iterator<Item = &'a str>) -> Option<Challenge> {
    let rank = |c: &Challenge| match c {
        Challenge::Basic => 0,
        Challenge::Digest(d)
            if matches!(d.algorithm, Algorithm::Sha256 | Algorithm::Sha256Sess) =>
        {
            2
        }
        Challenge::Digest(_) => 1,
    };
    values.filter_map(parse_challenge).max_by_key(rank)
}

/// Authorization state for one server: the last challenge and the nonce
/// count, so that following requests can be authorised pre-emptively.
#[derive(Debug, Clone)]
pub(crate) struct AuthState {
    user: String,
    pass: String,
    challenge: Option<Challenge>,
    nc: u32,
    cnonce: String,
}

impl AuthState {
    pub(crate) fn new(user: &str, pass: &str) -> Self {
        Self {
            user: user.to_owned(),
            pass: pass.to_owned(),
            challenge: None,
            nc: 0,
            cnonce: random_hex(8),
        }
    }

    /// Sets the challenge of a 401 response (resets the nonce count).
    pub(crate) fn set_challenge(&mut self, c: Challenge) {
        self.challenge = Some(c);
        self.nc = 0;
        self.cnonce = random_hex(8);
    }

    pub(crate) fn has_challenge(&self) -> bool {
        self.challenge.is_some()
    }

    /// `Authorization` header value for `method uri`, if a challenge is known.
    pub(crate) fn authorization(&mut self, method: &str, uri: &str) -> Option<String> {
        match self.challenge.as_ref()? {
            Challenge::Basic => {
                let raw = format!("{}:{}", self.user, self.pass);
                Some(format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(raw)))
            }
            Challenge::Digest(d) => {
                self.nc += 1;
                Some(digest_response(d, &self.user, &self.pass, method, uri, self.nc, &self.cnonce))
            }
        }
    }
}

fn quote(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn digest_response(
    d: &DigestChallenge,
    user: &str,
    pass: &str,
    method: &str,
    uri: &str,
    nc: u32,
    cnonce: &str,
) -> String {
    let alg = d.algorithm;
    let mut ha1 = alg.hash(&format!("{user}:{}:{pass}", d.realm));
    if alg.sess() {
        ha1 = alg.hash(&format!("{ha1}:{}:{cnonce}", d.nonce));
    }
    let ha2 = alg.hash(&format!("{method}:{uri}"));
    let nc_s = format!("{nc:08x}");
    let response = if d.qop_auth {
        alg.hash(&format!("{ha1}:{}:{nc_s}:{cnonce}:auth:{ha2}", d.nonce))
    } else {
        alg.hash(&format!("{ha1}:{}:{ha2}", d.nonce))
    };
    let mut h = format!(
        "Digest username=\"{}\", realm=\"{}\", nonce=\"{}\", uri=\"{}\", response=\"{response}\"",
        quote(user),
        quote(&d.realm),
        quote(&d.nonce),
        quote(uri)
    );
    if alg != Algorithm::Md5 {
        h.push_str(&format!(", algorithm={}", alg.name()));
    }
    if d.qop_auth {
        h.push_str(&format!(", qop=auth, nc={nc_s}, cnonce=\"{cnonce}\""));
    }
    if let Some(o) = &d.opaque {
        h.push_str(&format!(", opaque=\"{}\"", quote(o)));
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc2617_example() {
        // RFC 2617 section 3.5.
        let c = parse_challenge(
            r#"Digest realm="testrealm@host.com", qop="auth,auth-int", nonce="dcd98b7102dd2f0e8b11d0f600bfb0c093", opaque="5ccc069c403ebaf9f0171e9517f40e41""#,
        )
        .unwrap();
        let Challenge::Digest(d) = c else { panic!() };
        assert!(d.qop_auth);
        let h = digest_response(
            &d,
            "Mufasa",
            "Circle Of Life",
            "GET",
            "/dir/index.html",
            1,
            "0a4f113b",
        );
        assert!(h.contains("response=\"6629fae49393a05397450978507c4ef1\""), "{h}");
        assert!(h.contains("nc=00000001") && h.contains("opaque=\"5ccc069c"), "{h}");
    }

    #[test]
    fn rfc7616_sha256_example() {
        // RFC 7616 section 3.9.1.
        let c = parse_challenge(
            r#"Digest realm="http-auth@example.org", qop="auth, auth-int", algorithm=SHA-256, nonce="7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v", opaque="FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS""#,
        )
        .unwrap();
        let Challenge::Digest(d) = c else { panic!() };
        assert_eq!(d.algorithm, Algorithm::Sha256);
        let h = digest_response(
            &d,
            "Mufasa",
            "Circle of Life",
            "GET",
            "/dir/index.html",
            1,
            "f2/wE4q74E6zIJEtWaHKaf5wv/H5QzzpXusqGemxURZJ",
        );
        assert!(
            h.contains(
                "response=\"753927fa0e85d155564e2e272a28d1802ca10daf4496794697cf8db5856cb6c1\""
            ),
            "{h}"
        );
    }

    #[test]
    fn challenges_and_basic() {
        assert_eq!(parse_challenge("Basic realm=\"x\""), Some(Challenge::Basic));
        assert_eq!(parse_challenge("Bearer x"), None);
        assert_eq!(parse_challenge("Digest realm=\"r\", nonce=\"n\", qop=\"auth-int\""), None);
        let best =
            best_challenge(["Basic realm=\"r\"", "Digest realm=\"r\", nonce=\"n\""].into_iter());
        assert!(matches!(best, Some(Challenge::Digest(_))));
        let mut a = AuthState::new("Aladdin", "open sesame");
        assert!(a.authorization("GET", "/").is_none());
        a.set_challenge(Challenge::Basic);
        assert_eq!(a.authorization("GET", "/").unwrap(), "Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ==");
        // Digest without qop (RFC 2069 style, common on cameras).
        a.set_challenge(parse_challenge("Digest realm=\"r\", nonce=\"n\"").unwrap());
        let h = a.authorization("DESCRIBE", "rtsp://h/s").unwrap();
        assert!(!h.contains("qop") && h.contains("uri=\"rtsp://h/s\""), "{h}");
    }
}
