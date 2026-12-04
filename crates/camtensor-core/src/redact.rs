//! Credential redaction for anything shown to users: REST responses, error
//! messages and log lines.
//!
//! * URL user info (`rtsp://user:pass@host`) becomes `rtsp://***@host`.
//! * Values of sensitive parameters (`password=`, `token=`, `pwd=`, ...) in
//!   URLs or free text become `***`.
//! * In JSON documents, values of sensitive keys (`"password"`, `"token"`,
//!   ...) become `"***"` and every string is redacted as text.

/// Replacement for redacted values.
pub const REDACTED: &str = "***";

/// Parameter / field names whose values are secrets (compared
/// case-insensitively).
const SENSITIVE: &[&str] = &[
    "password",
    "passwd",
    "pass",
    "pwd",
    "pw",
    "secret",
    "client_secret",
    "token",
    "access_token",
    "refresh_token",
    "auth",
    "auth_token",
    "authorization",
    "api_key",
    "apikey",
    "credential",
    "credentials",
    "signature",
    "sig",
];

/// `true` if a parameter or field called `name` holds a secret.
pub fn is_sensitive_key(name: &str) -> bool {
    let n = name.trim().trim_matches('"');
    SENSITIVE.iter().any(|s| s.eq_ignore_ascii_case(n))
}

/// Redacts one URL (credentials in the user info and in sensitive query
/// parameters).
///
/// A URL that parses (`url::Url`) and has user info is rebuilt as
/// `scheme://***@host...` from the parsed host onwards, so user info with
/// any character (quotes, spaces, `<>`, `:`, `@`, percent escapes) is
/// removed. Anything else goes through [`redact_text`].
pub fn redact_url(url: &str) -> String {
    if let Ok(u) = url::Url::parse(url.trim())
        && (!u.username().is_empty() || u.password().is_some())
        && u.has_host()
    {
        let rebuilt = format!("{}://{REDACTED}@{}", u.scheme(), &u[url::Position::BeforeHost..]);
        // The text pass also catches what the parser may have read
        // differently (e.g. an unescaped '/' in a password).
        return redact_text(&rebuilt);
    }
    redact_text(url)
}

fn is_token_end(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'<' | b'>' | b'`')
}

/// Redacts credentials anywhere in free text (error messages, log lines).
pub fn redact_text(text: &str) -> String {
    redact_params(&redact_userinfo(text))
}

/// `scheme://user:pass@host` -> `scheme://***@host` for every URL in `text`.
///
/// The user info ends at the farther of
///
/// * the last `@` before the first `/` after `scheme://` (on the same
///   line), so passwords with spaces, quotes, `<>`, `` ` ``, `:`, `?` or
///   `#` are covered, and
/// * the last `@` before the query or fragment of the whitespace-delimited
///   token, so passwords with an unescaped `/` are covered.
///
/// An `@` later in the text (an e-mail address after a URL without
/// credentials) can redact more than needed; that errs on the safe side.
fn redact_userinfo(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while let Some(rel) = text[i..].find("://") {
        let start = i + rel + 3;
        let line_end = b[start..].iter().position(|&c| c == b'\n' || c == b'\r');
        let line_end = line_end.map_or(b.len(), |p| start + p);
        let line = &text[start..line_end];
        let authority = &line[..line.find('/').unwrap_or(line.len())];
        let by_slash = authority.rfind('@');
        // The URL token ends at whitespace or a quote.
        let end = b[start..].iter().position(|&c| is_token_end(c)).map_or(b.len(), |p| start + p);
        let token = &text[start..end];
        let limit = token.find(['?', '#']).unwrap_or(token.len());
        let by_token = token[..limit].rfind('@');
        out.push_str(&text[i..start]);
        match by_slash.max(by_token) {
            Some(at) if at > 0 => {
                out.push_str(REDACTED);
                // Continue after the '@' (the host may hold another URL's
                // "://", which the loop then handles).
                i = start + at;
            }
            _ => {
                out.push_str(token);
                i = end;
            }
        }
    }
    out.push_str(&text[i..]);
    out
}

/// `password=secret` -> `password=***` (also `:` separators and JSON-ish
/// `"password":"secret"`).
fn redact_params(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut i = 0;
    while i < b.len() {
        // Start of an identifier not preceded by an identifier character.
        let boundary = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if !(boundary && (b[i].is_ascii_alphabetic() || b[i] == b'_')) {
            i += 1;
            continue;
        }
        let key_end = b[i..]
            .iter()
            .position(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
            .map_or(b.len(), |p| i + p);
        let key = &text[i..key_end];
        // Separator: `=`, or `"key": "value"` / `key: value`.
        let mut j = key_end;
        if j < b.len() && b[j] == b'"' {
            j += 1;
        }
        let sep_ok = j < b.len() && (b[j] == b'=' || b[j] == b':');
        if !(sep_ok && is_sensitive_key(key)) {
            i = key_end;
            continue;
        }
        let is_eq = b[j] == b'=';
        j += 1;
        if !is_eq {
            // `key: value` only for quoted keys or when followed by a space
            // (avoids "rtsp://pass:word" style false positives being missed
            // elsewhere and keeps `token:abc` in prose rare).
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
        }
        let quoted = j < b.len() && (b[j] == b'"' || b[j] == b'\'');
        let (vstart, vend) = if quoted {
            let q = b[j];
            let s = j + 1;
            let mut k = s;
            while k < b.len() && b[k] != q {
                if b[k] == b'\\' {
                    k += 1;
                }
                k += 1;
            }
            (s, k.min(b.len()))
        } else {
            let s = j;
            let e = b[s..]
                .iter()
                .position(|&c| {
                    is_token_end(c) || matches!(c, b'&' | b'#' | b';' | b',' | b')' | b']' | b'}')
                })
                .map_or(b.len(), |p| s + p);
            (s, e)
        };
        if vend > vstart && &text[vstart..vend] != REDACTED {
            out.push_str(&text[last..vstart]);
            out.push_str(REDACTED);
            last = vend;
        }
        i = vend.max(key_end);
    }
    out.push_str(&text[last..]);
    out
}

/// Redacts a JSON document in place: sensitive keys get `"***"`, every other
/// string is redacted as text.
pub fn redact_json(v: &mut serde_json::Value) {
    use serde_json::Value;
    match v {
        Value::String(s) => {
            let r = redact_text(s);
            if r != *s {
                *s = r;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(redact_json),
        Value::Object(m) => {
            for (k, val) in m.iter_mut() {
                if is_sensitive_key(k) && !val.is_null() {
                    *val = Value::String(REDACTED.into());
                } else {
                    redact_json(val);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        assert_eq!(redact_url("rtsp://u:p@host:554/x"), "rtsp://***@host:554/x");
        assert_eq!(redact_url("rtsp://host/x"), "rtsp://host/x");
        assert_eq!(redact_url("rtsp://admin:pa/ss@cam/s1"), "rtsp://***@cam/s1");
        assert_eq!(redact_url("rtsp://adm%40in:p%3Ass@cam:554/s1"), "rtsp://***@cam:554/s1");
        assert_eq!(
            redact_url("rtsp://cam/s?user=bob&password=hunter2&ch=1"),
            "rtsp://cam/s?user=bob&password=***&ch=1"
        );
        assert_eq!(redact_url("http://h/x?Token=abc#f"), "http://h/x?Token=***#f");
        assert_eq!(redact_url("rtsp://cam/s?passwordless=1"), "rtsp://cam/s?passwordless=1");
        assert_eq!(redact_url("file:videos/a@b.mp4"), "file:videos/a@b.mp4");
    }

    #[test]
    fn special_characters_in_user_info() {
        for c in ['\'', '"', ' ', '<', '>', '`', ':', '@', '?', '#', '/', '\\', ';', ',', '&', '%']
        {
            let pass = format!("se{c}cr{c}et");
            let user = format!("ad{c}min");
            for url in [
                format!("rtsp://admin:{pass}@cam:554/s1"),
                format!("rtsp://{user}:{pass}@cam/s1?ch=1"),
                format!("rtsp://admin:{pass}@[fe80::1%25eth0]:554/s"),
                format!("rtsp://admin:{pass}@[2001:db8::7]/s"),
                format!("rtsp://{user}@10.0.0.2"),
            ] {
                for (what, r) in [
                    ("url", redact_url(&url)),
                    ("text", redact_text(&format!("connect to {url} failed"))),
                    ("quoted", redact_text(&format!("invalid url \"{url}\": bad port"))),
                    ("debug", redact_text(&format!("{url:?}"))),
                    ("single", redact_text(&format!("open '{url}'\nnext line"))),
                ] {
                    assert!(!r.contains("cr") && !r.contains("min"), "{what}: {url:?} -> {r:?}");
                    assert!(r.contains("***@"), "{what}: {url:?} -> {r:?}");
                }
            }
        }
        // Percent-encoded user info.
        for url in [
            "rtsp://adm%40in:p%3Ass@cam:554/s1",
            "rtsp://admin:se%22cr%20et%3C%3E@cam/s1",
            "rtsp://admin:%F0%9F%94%91@cam/s1",
        ] {
            assert_eq!(redact_url(url), url.replacen(&url[7..url.find("@cam").unwrap()], "***", 1));
            assert!(redact_text(&format!("x {url} y")).contains("rtsp://***@cam"));
        }
        // IPv6 hosts are kept.
        assert_eq!(redact_url("rtsp://u:p@[fe80::1]:554/x"), "rtsp://***@[fe80::1]:554/x");
        assert_eq!(redact_url("rtsp://[::1]:554/x"), "rtsp://[::1]:554/x");
        assert_eq!(
            redact_text("rtsp://[::1]/x and rtsp://u:p@[::2]/y"),
            "rtsp://[::1]/x and rtsp://***@[::2]/y"
        );
        // Unicode in a password.
        assert_eq!(redact_text("rtsp://u:pä ss@h/x"), "rtsp://***@h/x");
        // Two URLs on one line.
        assert_eq!(
            redact_text("a rtsp://cam1:554/x b rtsp://u:p q@cam2/y"),
            "a rtsp://cam1:554/x b rtsp://***@cam2/y"
        );
    }

    #[test]
    fn free_text() {
        let s = "DESCRIBE rtsp://bob:hunter2@10.0.0.2/live failed; retry rtsp://x/y?pwd=abc";
        let r = redact_text(s);
        assert!(!r.contains("hunter2") && !r.contains("abc") && !r.contains("bob"), "{r}");
        assert!(r.contains("rtsp://***@10.0.0.2/live"));
        assert_eq!(redact_text(r#"{"password": "x y", "a": 1}"#), r#"{"password": "***", "a": 1}"#);
        assert_eq!(redact_text("api_key=K1, ok"), "api_key=***, ok");
        assert_eq!(redact_text("no secrets here: token"), "no secrets here: token");
        assert_eq!(redact_text("ünïcode rtsp://ü:p@h/x"), "ünïcode rtsp://***@h/x");
        // Idempotent.
        assert_eq!(redact_text(&r), r);
    }

    #[test]
    fn json() {
        let mut v = serde_json::json!({
            "streams": [{"url": "rtsp://a:b@h/x", "username": "a", "password": "b"}],
            "metadata": {"token": "t0k", "mqtt": {"password": null}},
        });
        redact_json(&mut v);
        let s = v.to_string();
        assert!(!s.contains("a:b") && !s.contains("t0k") && !s.contains("\"b\""), "{s}");
        assert_eq!(v["streams"][0]["url"], "rtsp://***@h/x");
        assert_eq!(v["metadata"]["mqtt"]["password"], serde_json::Value::Null);
    }
}
