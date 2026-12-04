//! A mock ONVIF camera for tests: a WS-Discovery responder (UDP, unicast
//! probes) and a SOAP device/media service (HTTP) with WS-Security
//! `PasswordDigest` or HTTP Digest authentication, a skewed clock, Media1
//! and optionally Media2.

#![allow(dead_code)]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use md5::Md5;
use sha1::{Digest as _, Sha1};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UdpSocket};
use tokio::task::JoinHandle;

/// How the mock checks credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Auth {
    /// WS-Security UsernameToken (PasswordDigest), checked against the
    /// device clock (+-30 s).
    WsSecurity,
    /// HTTP Digest (MD5, qop=auth) only; requests without it get 401.
    HttpDigest,
    /// HTTP Basic only.
    HttpBasic,
}

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub user: String,
    pub pass: String,
    pub auth: Auth,
    /// Device clock minus real time, in seconds.
    pub clock_skew: i64,
    pub media2: bool,
    /// `GetServices` answers with a fault (old devices): the client must
    /// use `GetCapabilities`.
    pub no_get_services: bool,
    pub name: String,
    pub hardware: String,
    /// Service address advertised in `ProbeMatches` (default: the mock's
    /// own HTTP address), to simulate spoofed answers.
    pub xaddr: Option<String>,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            user: "admin".into(),
            pass: "s3cret!".into(),
            auth: Auth::WsSecurity,
            clock_skew: 0,
            media2: true,
            no_get_services: false,
            name: "Mock Cam".into(),
            hardware: "MC-1000".into(),
            xaddr: None,
        }
    }
}

/// A running mock device.
pub struct MockDevice {
    pub http: SocketAddr,
    pub udp: SocketAddr,
    /// Stream URI returned for each profile token (changeable at runtime).
    pub uris: Arc<Mutex<HashMap<String, String>>>,
    /// Log of handled operations: `"<op> ok"` / `"<op> denied: ..."`.
    pub log: Arc<Mutex<Vec<String>>>,
    tasks: Vec<JoinHandle<()>>,
}

impl Drop for MockDevice {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

impl MockDevice {
    pub async fn start(cfg: MockConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = listener.local_addr().unwrap();
        let udp_sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let udp = udp_sock.local_addr().unwrap();
        let mut uris = HashMap::new();
        uris.insert("main".to_owned(), "rtsp://127.0.0.1:1/main".to_owned());
        uris.insert("sub".to_owned(), "rtsp://127.0.0.1:1/sub".to_owned());
        let uris = Arc::new(Mutex::new(uris));
        let log = Arc::new(Mutex::new(Vec::new()));
        let st = Arc::new(State { cfg: cfg.clone(), http, uris: uris.clone(), log: log.clone() });
        let s2 = st.clone();
        let http_task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else { continue };
                let st = s2.clone();
                tokio::spawn(async move {
                    let _ = serve_http(sock, &st).await;
                });
            }
        });
        let s3 = st.clone();
        let udp_task = tokio::spawn(async move {
            let mut buf = vec![0u8; 65536];
            loop {
                let Ok((n, from)) = udp_sock.recv_from(&mut buf).await else { continue };
                let msg = String::from_utf8_lossy(&buf[..n]).into_owned();
                if !msg.contains("Probe") || !msg.contains("NetworkVideoTransmitter") {
                    continue;
                }
                let id = between(&msg, "MessageID>", "</").unwrap_or_default();
                let _ = udp_sock.send_to(s3.probe_match(&id).as_bytes(), from).await;
            }
        });
        Self { http, udp, uris, log, tasks: vec![http_task, udp_task] }
    }

    pub fn device_url(&self) -> String {
        format!("http://{}/onvif/device_service", self.http)
    }

    pub fn set_uri(&self, token: &str, uri: &str) {
        self.uris.lock().unwrap().insert(token.to_owned(), uri.to_owned());
    }

    pub fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }

    pub fn count(&self, entry: &str) -> usize {
        self.log().iter().filter(|l| l.as_str() == entry).count()
    }
}

struct State {
    cfg: MockConfig,
    http: SocketAddr,
    uris: Arc<Mutex<HashMap<String, String>>>,
    log: Arc<Mutex<Vec<String>>>,
}

fn between(s: &str, start: &str, end: &str) -> Option<String> {
    let i = s.find(start)? + start.len();
    let j = s[i..].find(end)? + i;
    Some(s[i..j].trim().to_owned())
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64
}

fn civil(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// `YYYY-MM-DDTHH:MM:SSZ` -> Unix seconds.
fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim().trim_end_matches('Z');
    let (date, time) = s.split_once('T')?;
    let mut d = date.split('-').map(|x| x.parse::<i64>());
    let (y, mo, da) = (d.next()?.ok()?, d.next()?.ok()?, d.next()?.ok()?);
    let mut t = time.split(':').map(|x| x.split('.').next().unwrap_or("0").parse::<i64>());
    let (h, mi, se) = (t.next()?.ok()?, t.next()?.ok()?, t.next()?.ok()?);
    Some(days(y, mo, da) * 86_400 + h * 3600 + mi * 60 + se)
}

fn envelope(body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<env:Envelope xmlns:env="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tr2="http://www.onvif.org/ver20/media/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema" xmlns:ter="http://www.onvif.org/ver10/error"><env:Body>{body}</env:Body></env:Envelope>"#
    )
}

fn fault(sub: &str, reason: &str) -> String {
    envelope(&format!(
        "<env:Fault><env:Code><env:Value>env:Sender</env:Value><env:Subcode><env:Value>{sub}</env:Value></env:Subcode></env:Code><env:Reason><env:Text xml:lang=\"en\">{reason}</env:Text></env:Reason></env:Fault>"
    ))
}

fn md5_hex(s: &str) -> String {
    Md5::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// Splits `k="v", k=v` (no escapes needed for the test).
fn params(s: &str) -> HashMap<String, String> {
    s.split(',')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().trim_matches('"').to_owned()))
        .collect()
}

impl State {
    fn record(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }

    fn probe_match(&self, relates_to: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope" xmlns:wsa="http://schemas.xmlsoap.org/ws/2004/08/addressing" xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><SOAP-ENV:Header><wsa:MessageID>uuid:mock-reply</wsa:MessageID><wsa:RelatesTo>{relates_to}</wsa:RelatesTo><wsa:To>http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</wsa:To><wsa:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</wsa:Action></SOAP-ENV:Header><SOAP-ENV:Body><d:ProbeMatches><d:ProbeMatch><wsa:EndpointReference><wsa:Address>urn:uuid:00000000-0000-4000-8000-{:012}</wsa:Address></wsa:EndpointReference><d:Types>dn:NetworkVideoTransmitter</d:Types><d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/{} onvif://www.onvif.org/hardware/{}</d:Scopes><d:XAddrs>{}</d:XAddrs><d:MetadataVersion>1</d:MetadataVersion></d:ProbeMatch></d:ProbeMatches></SOAP-ENV:Body></SOAP-ENV:Envelope>"#,
            self.http.port(),
            self.cfg.name.replace(' ', "%20"),
            self.cfg.hardware,
            self.cfg
                .xaddr
                .clone()
                .unwrap_or_else(|| format!("http://{}/onvif/device_service", self.http))
        )
    }

    /// Checks credentials; `Err((status, extra headers, body))` to reject.
    fn check_auth(
        &self,
        method_uri: &str,
        headers: &HashMap<String, String>,
        body: &str,
    ) -> Result<(), (u16, String, String)> {
        match self.cfg.auth {
            Auth::WsSecurity => {
                let (Some(user), Some(digest), Some(nonce), Some(created)) = (
                    between(body, "Username>", "</"),
                    between(body, "#PasswordDigest\">", "</"),
                    between(body, "Base64Binary\">", "</"),
                    between(body, "Created>", "</"),
                ) else {
                    return Err((
                        400,
                        String::new(),
                        fault("ter:NotAuthorized", "no UsernameToken"),
                    ));
                };
                let raw_nonce =
                    base64::engine::general_purpose::STANDARD.decode(nonce).unwrap_or_default();
                let mut h = Sha1::new();
                h.update(&raw_nonce);
                h.update(created.as_bytes());
                h.update(self.cfg.pass.as_bytes());
                let want = base64::engine::general_purpose::STANDARD.encode(h.finalize());
                let device_now = now() + self.cfg.clock_skew;
                let skew_ok = parse_time(&created).is_some_and(|t| (t - device_now).abs() <= 30);
                if user != self.cfg.user || digest != want {
                    return Err((
                        400,
                        String::new(),
                        fault("ter:NotAuthorized", "Sender not Authorized"),
                    ));
                }
                if !skew_ok {
                    return Err((
                        400,
                        String::new(),
                        fault("ter:NotAuthorized", "Created outside the time window"),
                    ));
                }
                Ok(())
            }
            Auth::HttpDigest => {
                let realm = "mock";
                let nonce = "a1b2c3d4e5f6";
                let challenge = format!(
                    "WWW-Authenticate: Digest realm=\"{realm}\", qop=\"auth\", nonce=\"{nonce}\", algorithm=MD5\r\n"
                );
                let deny = || Err((401, challenge.clone(), String::new()));
                let Some(a) = headers.get("authorization") else { return deny() };
                let Some(p) = a.strip_prefix("Digest ") else { return deny() };
                let p = params(p);
                let g = |k: &str| p.get(k).cloned().unwrap_or_default();
                let ha1 = md5_hex(&format!("{}:{realm}:{}", self.cfg.user, self.cfg.pass));
                let ha2 = md5_hex(&format!("POST:{}", g("uri")));
                let want =
                    md5_hex(&format!("{ha1}:{nonce}:{}:{}:auth:{ha2}", g("nc"), g("cnonce")));
                if g("username") != self.cfg.user
                    || g("response") != want
                    || g("uri") != method_uri
                    || g("qop") != "auth"
                {
                    return deny();
                }
                Ok(())
            }
            Auth::HttpBasic => {
                let want = base64::engine::general_purpose::STANDARD
                    .encode(format!("{}:{}", self.cfg.user, self.cfg.pass));
                if headers.get("authorization").and_then(|a| a.strip_prefix("Basic "))
                    == Some(want.as_str())
                {
                    return Ok(());
                }
                Err((401, "WWW-Authenticate: Basic realm=\"mock\"\r\n".into(), String::new()))
            }
        }
    }

    fn handle(
        &self,
        path: &str,
        headers: &HashMap<String, String>,
        body: &str,
    ) -> (u16, String, String) {
        // Operation: first element in the SOAP body.
        let op = body
            .find("Body>")
            .and_then(|i| {
                let rest = &body[i + 5..];
                let rest = &rest[rest.find('<')? + 1..];
                let end = rest.find(|c: char| c.is_whitespace() || c == '>' || c == '/')?;
                Some(rest[..end].rsplit(':').next().unwrap_or_default().to_owned())
            })
            .unwrap_or_default();
        if op == "GetSystemDateAndTime" {
            self.record(format!("{op} ok"));
            let t = now() + self.cfg.clock_skew;
            let (y, m, d) = civil(t.div_euclid(86_400));
            let s = t.rem_euclid(86_400);
            return (
                200,
                String::new(),
                envelope(&format!(
                    "<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime><tt:DateTimeType>Manual</tt:DateTimeType><tt:DaylightSavings>false</tt:DaylightSavings><tt:UTCDateTime><tt:Time><tt:Hour>{}</tt:Hour><tt:Minute>{}</tt:Minute><tt:Second>{}</tt:Second></tt:Time><tt:Date><tt:Year>{y}</tt:Year><tt:Month>{m}</tt:Month><tt:Day>{d}</tt:Day></tt:Date></tt:UTCDateTime></tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>",
                    s / 3600,
                    (s / 60) % 60,
                    s % 60
                )),
            );
        }
        if let Err((code, hdrs, body)) = self.check_auth(path, headers, body) {
            self.record(format!("{op} denied {code}"));
            return (code, hdrs, body);
        }
        self.record(format!("{op} ok"));
        // Service addresses use an "internal" host, as behind NAT.
        let internal = format!("http://10.255.255.1:{}", self.http.port());
        let token = between(body, "ProfileToken>", "</").unwrap_or_default();
        let resp = match op.as_str() {
            "GetDeviceInformation" => "<tds:GetDeviceInformationResponse><tds:Manufacturer>MockVision</tds:Manufacturer><tds:Model>MC-1000</tds:Model><tds:FirmwareVersion>1.2.3</tds:FirmwareVersion><tds:SerialNumber>SN0001</tds:SerialNumber><tds:HardwareId>HW42</tds:HardwareId></tds:GetDeviceInformationResponse>".to_owned(),
            "GetServices" if self.cfg.no_get_services => {
                return (400, String::new(), fault("ter:ActionNotSupported", "GetServices not supported"));
            }
            "GetServices" => {
                let mut s = format!("<tds:GetServicesResponse><tds:Service><tds:Namespace>http://www.onvif.org/ver10/device/wsdl</tds:Namespace><tds:XAddr>{internal}/onvif/device_service</tds:XAddr><tds:Version><tt:Major>2</tt:Major><tt:Minor>60</tt:Minor></tds:Version></tds:Service><tds:Service><tds:Namespace>http://www.onvif.org/ver10/media/wsdl</tds:Namespace><tds:XAddr>{internal}/onvif/media_service</tds:XAddr><tds:Version><tt:Major>2</tt:Major><tt:Minor>60</tt:Minor></tds:Version></tds:Service>");
                if self.cfg.media2 {
                    s.push_str(&format!("<tds:Service><tds:Namespace>http://www.onvif.org/ver20/media/wsdl</tds:Namespace><tds:XAddr>{internal}/onvif/media2_service</tds:XAddr><tds:Version><tt:Major>2</tt:Major><tt:Minor>60</tt:Minor></tds:Version></tds:Service>"));
                }
                s.push_str("</tds:GetServicesResponse>");
                s
            }
            "GetCapabilities" => format!("<tds:GetCapabilitiesResponse><tds:Capabilities><tt:Device><tt:XAddr>{internal}/onvif/device_service</tt:XAddr></tt:Device><tt:Media><tt:XAddr>{internal}/onvif/media_service</tt:XAddr><tt:StreamingCapabilities><tt:RTP_TCP>true</tt:RTP_TCP></tt:StreamingCapabilities></tt:Media></tds:Capabilities></tds:GetCapabilitiesResponse>"),
            "GetProfiles" if path.ends_with("/media2_service") => {
                let p = |t: &str, n: &str, w: u32, h: u32, fps: u32| format!(
                    "<tr2:Profiles token=\"{t}\" fixed=\"true\"><tr2:Name>{n}</tr2:Name><tr2:Configurations><tr2:VideoEncoder token=\"ve_{t}\" GovLength=\"25\" Profile=\"Main\"><tt:Name>ve</tt:Name><tt:UseCount>1</tt:UseCount><tt:Encoding>H264</tt:Encoding><tt:Resolution><tt:Width>{w}</tt:Width><tt:Height>{h}</tt:Height></tt:Resolution><tt:RateControl ConstantBitRate=\"false\"><tt:FrameRateLimit>{fps}</tt:FrameRateLimit><tt:BitrateLimit>2048</tt:BitrateLimit></tt:RateControl><tt:Quality>4</tt:Quality></tr2:VideoEncoder></tr2:Configurations></tr2:Profiles>"
                );
                format!("<tr2:GetProfilesResponse><tr2:Profiles token=\"audio\" fixed=\"true\"><tr2:Name>audio only</tr2:Name><tr2:Configurations/></tr2:Profiles>{}{}</tr2:GetProfilesResponse>", p("main", "mainStream", 320, 240, 25), p("sub", "subStream", 160, 120, 10))
            }
            "GetProfiles" => {
                let p = |t: &str, n: &str, w: u32, h: u32, fps: u32| format!(
                    "<trt:Profiles token=\"{t}\" fixed=\"true\"><tt:Name>{n}</tt:Name><tt:VideoSourceConfiguration token=\"vs\"><tt:Name>vs</tt:Name><tt:UseCount>2</tt:UseCount><tt:SourceToken>src</tt:SourceToken><tt:Bounds x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\"/></tt:VideoSourceConfiguration><tt:VideoEncoderConfiguration token=\"ve_{t}\"><tt:Name>ve</tt:Name><tt:UseCount>1</tt:UseCount><tt:Encoding>H264</tt:Encoding><tt:Resolution><tt:Width>{w}</tt:Width><tt:Height>{h}</tt:Height></tt:Resolution><tt:Quality>4</tt:Quality><tt:RateControl><tt:FrameRateLimit>{fps}</tt:FrameRateLimit><tt:EncodingInterval>1</tt:EncodingInterval><tt:BitrateLimit>2048</tt:BitrateLimit></tt:RateControl></tt:VideoEncoderConfiguration></trt:Profiles>"
                );
                format!("<trt:GetProfilesResponse><trt:Profiles token=\"audio\" fixed=\"true\"><tt:Name>audio only</tt:Name></trt:Profiles>{}{}</trt:GetProfilesResponse>", p("main", "mainStream", 320, 240, 25), p("sub", "subStream", 160, 120, 10))
            }
            "GetStreamUri" => {
                let Some(uri) = self.uris.lock().unwrap().get(&token).cloned() else {
                    return (400, String::new(), fault("ter:InvalidArgVal", "no such profile"));
                };
                if path.ends_with("/media2_service") {
                    format!("<tr2:GetStreamUriResponse><tr2:Uri>{uri}</tr2:Uri></tr2:GetStreamUriResponse>")
                } else {
                    format!("<trt:GetStreamUriResponse><trt:MediaUri><tt:Uri>{uri}</tt:Uri><tt:InvalidAfterConnect>false</tt:InvalidAfterConnect><tt:InvalidAfterReboot>false</tt:InvalidAfterReboot><tt:Timeout>PT0S</tt:Timeout></trt:MediaUri></trt:GetStreamUriResponse>")
                }
            }
            _ => return (400, String::new(), fault("ter:ActionNotSupported", &format!("{op} not supported"))),
        };
        self.record(format!(
            "{op} {}",
            if path.ends_with("/media2_service") { "media2" } else { "media1/device" }
        ));
        (200, String::new(), envelope(&resp))
    }
}

async fn serve_http(mut sock: TcpStream, st: &State) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let (head_end, len) = loop {
        let n = sock.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..i]).to_ascii_lowercase();
            let len = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            break (i + 4, len);
        }
    };
    while buf.len() < head_end + len {
        let n = sock.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let head = String::from_utf8_lossy(&buf[..head_end - 4]).into_owned();
    let mut lines = head.split("\r\n");
    let path = lines.next().unwrap_or_default().split(' ').nth(1).unwrap_or_default().to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let body = String::from_utf8_lossy(&buf[head_end..head_end + len]).into_owned();
    let (code, extra, resp) = st.handle(&path, &headers, &body);
    let reason = match code {
        200 => "OK",
        401 => "Unauthorized",
        _ => "Bad Request",
    };
    // Chunked responses, as many cameras send them.
    let mut out = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/soap+xml; charset=utf-8\r\n{extra}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    for part in resp.as_bytes().chunks(700) {
        out.push_str(&format!("{:x}\r\n", part.len()));
        out.push_str(std::str::from_utf8(part).unwrap_or_default());
        out.push_str("\r\n");
    }
    out.push_str("0\r\n\r\n");
    sock.write_all(out.as_bytes()).await?;
    sock.shutdown().await
}
