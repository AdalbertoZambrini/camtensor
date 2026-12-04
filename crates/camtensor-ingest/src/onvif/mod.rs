//! ONVIF: WS-Discovery and the device/media services needed to find a
//! camera's RTSP stream URIs.
//!
//! * [`discover`] multicasts one WS-Discovery `Probe` for
//!   `NetworkVideoTransmitter`s and lists the answering devices (name and
//!   hardware from their scopes, service addresses). With credentials it
//!   also queries every device ([`Client`]) for its information, profiles
//!   and stream URIs.
//! * [`Client`] talks SOAP 1.2 over HTTP: `GetSystemDateAndTime` (the
//!   camera's clock offset is applied to WS-Security timestamps),
//!   `GetServices` (falling back on `GetCapabilities`),
//!   `GetDeviceInformation`, and `GetProfiles`/`GetStreamUri` of Media2
//!   when the device has it, Media1 otherwise. Requests carry a WS-Security
//!   `UsernameToken` with `PasswordDigest`; when the device answers
//!   `401 Unauthorized` the client switches to HTTP Digest (or Basic).
//! * [`resolve`] turns an `onvif://user:pass@host[:port]/?profile=<token|index>`
//!   source URL into the RTSP URI of that profile, with the credentials
//!   added when the camera's URI has none. The RTSP source calls it on
//!   every (re)connect, since cameras may change their URIs.

use std::net::{IpAddr, SocketAddr};
use std::sync::Mutex;
use std::time::Duration;

use base64::Engine as _;
use serde::Serialize;
use sha1::{Digest as _, Sha1};
use url::Url;

use crate::auth::{AuthState, Challenge, best_challenge};
use crate::util::{
    days_from_civil, encode_userinfo, format_utc, now_unix, percent_decode, random_bytes,
};
use crate::xml::{self, Element, escape};

mod discovery;
mod http;

pub use discovery::MULTICAST_ADDR;

const NS_DEVICE: &str = "http://www.onvif.org/ver10/device/wsdl";
const NS_MEDIA1: &str = "http://www.onvif.org/ver10/media/wsdl";
const NS_MEDIA2: &str = "http://www.onvif.org/ver20/media/wsdl";
const DEFAULT_PATH: &str = "/onvif/device_service";
/// Timeout of one SOAP request.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// An ONVIF error (transport, SOAP fault or authorization).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnvifError {
    msg: String,
    auth: bool,
}

impl OnvifError {
    fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), auth: false }
    }

    fn auth(msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), auth: true }
    }

    /// `true` when the device rejected the credentials.
    pub fn is_auth(&self) -> bool {
        self.auth
    }
}

impl std::fmt::Display for OnvifError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for OnvifError {}

/// Result of ONVIF operations.
pub type Result<T> = std::result::Result<T, OnvifError>;

/// Discovery settings.
#[derive(Clone)]
pub struct DiscoverOptions {
    /// How long to collect answers.
    pub timeout: Duration,
    /// With credentials, every device is queried for its information,
    /// profiles and stream URIs.
    pub username: Option<String>,
    /// Password for `username`.
    pub password: Option<String>,
    /// Local address to send from (selects the interface on multi-homed
    /// hosts); default: any.
    pub bind: Option<IpAddr>,
    /// Probe destinations; default: the multicast group
    /// [`MULTICAST_ADDR`]. Unicast addresses reach devices on other
    /// subnets.
    ///
    /// Answers are only accepted if they relate to our probe, and only the
    /// service addresses whose host is the IP address the answer came from
    /// are kept (a device cannot point the credentialed queries at another
    /// host). With unicast targets only, answers from other addresses than
    /// the targets are ignored.
    pub targets: Vec<SocketAddr>,
    /// Send the credentials with HTTP Basic over plain `http://` when a
    /// device asks for it (anyone on the network path can read them).
    /// Default `false`: such devices fail with an error instead. WS-Security
    /// and HTTP Digest never send the password itself.
    pub allow_basic_over_http: bool,
}

impl Default for DiscoverOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(3),
            username: None,
            password: None,
            bind: None,
            targets: Vec::new(),
            allow_basic_over_http: false,
        }
    }
}

impl std::fmt::Debug for DiscoverOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscoverOptions")
            .field("timeout", &self.timeout)
            .field("username", &self.username)
            .field("password", &self.password.as_ref().map(|_| "<redacted>"))
            .field("bind", &self.bind)
            .field("targets", &self.targets)
            .field("allow_basic_over_http", &self.allow_basic_over_http)
            .finish()
    }
}

/// A device found by WS-Discovery.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct OnvifDevice {
    /// Endpoint reference (usually `urn:uuid:...`).
    pub endpoint: String,
    /// Host of the first service address.
    pub address: String,
    /// Device service addresses (`XAddrs`).
    pub xaddrs: Vec<String>,
    /// `onvif://www.onvif.org/name/...` scope.
    pub name: Option<String>,
    /// `onvif://www.onvif.org/hardware/...` scope.
    pub hardware: Option<String>,
    /// `onvif://www.onvif.org/location/...` scope.
    pub location: Option<String>,
    /// Advertised types.
    pub types: Vec<String>,
    /// All scopes.
    pub scopes: Vec<String>,
    /// Device information (queried with credentials).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub info: Option<DeviceInfo>,
    /// Media profiles (queried with credentials).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<Profile>,
    /// Why querying the device failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// `GetDeviceInformation`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DeviceInfo {
    /// Manufacturer.
    pub manufacturer: String,
    /// Model.
    pub model: String,
    /// Firmware version.
    pub firmware_version: String,
    /// Serial number.
    pub serial_number: String,
    /// Hardware ID.
    pub hardware_id: String,
}

/// A media profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Profile {
    /// Profile token (use it as `?profile=<token>`).
    pub token: String,
    /// Display name.
    pub name: String,
    /// Video codec (`h264`, `h265`, `mjpeg`, `mpeg4`, ...), if the profile
    /// has a video encoder.
    pub codec: Option<String>,
    /// Encoded width.
    pub width: Option<u32>,
    /// Encoded height.
    pub height: Option<u32>,
    /// Frame rate limit.
    pub fps: Option<f64>,
    /// RTSP URI (filled by [`Client::fill_stream_uris`] / [`discover`]),
    /// without credentials.
    pub stream_uri: Option<String>,
    /// Media service version the profile came from (1 or 2).
    pub media: u8,
}

/// Which credentials scheme a device accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthMode {
    /// WS-Security `UsernameToken` (`PasswordDigest`) in the SOAP header.
    WsSecurity,
    /// HTTP Digest/Basic only.
    Http,
    /// Both (devices that check the SOAP header behind an HTTP auth proxy).
    Both,
}

struct AuthCtx {
    mode: AuthMode,
    http: Option<AuthState>,
}

/// Options of [`Client::connect_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ClientOptions {
    /// Answer an HTTP Basic challenge over plain `http://` (the password
    /// travels in clear text). Default `false`: the request fails instead.
    pub allow_basic_over_http: bool,
}

impl ClientOptions {
    /// Options with `allow_basic_over_http` set to `allow`.
    pub fn allow_basic_over_http(mut self, allow: bool) -> Self {
        self.allow_basic_over_http = allow;
        self
    }
}

/// SOAP client of one ONVIF device.
pub struct Client {
    device_url: Url,
    username: Option<String>,
    password: String,
    /// Device clock minus local clock, in seconds.
    clock_offset: i64,
    media1: Option<Url>,
    media2: Option<Url>,
    auth: Mutex<AuthCtx>,
    opts: ClientOptions,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("device_url", &self.device_url.as_str())
            .field("username", &self.username)
            .field("clock_offset", &self.clock_offset)
            .field("media1", &self.media1.as_ref().map(Url::as_str))
            .field("media2", &self.media2.as_ref().map(Url::as_str))
            .finish()
    }
}

fn envelope(header: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="{NS_DEVICE}" xmlns:trt="{NS_MEDIA1}" xmlns:tr2="{NS_MEDIA2}" xmlns:tt="http://www.onvif.org/ver10/schema"><s:Header>{header}</s:Header><s:Body>{body}</s:Body></s:Envelope>"#
    )
}

/// WS-Security `UsernameToken` with `PasswordDigest =
/// Base64(SHA-1(nonce + created + password))`.
pub(crate) fn ws_security_header(user: &str, pass: &str, nonce: &[u8], created: &str) -> String {
    let mut h = Sha1::new();
    h.update(nonce);
    h.update(created.as_bytes());
    h.update(pass.as_bytes());
    let b64 = base64::engine::general_purpose::STANDARD;
    let digest = b64.encode(h.finalize());
    format!(
        r#"<wsse:Security s:mustUnderstand="1" xmlns:wsse="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd" xmlns:wsu="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"><wsse:UsernameToken><wsse:Username>{}</wsse:Username><wsse:Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</wsse:Password><wsse:Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">{}</wsse:Nonce><wsu:Created>{created}</wsu:Created></wsse:UsernameToken></wsse:Security>"#,
        escape(user),
        b64.encode(nonce)
    )
}

/// `Code/Subcode/Value` and `Reason/Text` of a SOAP fault.
fn fault_text(fault: &Element) -> (String, bool) {
    let mut codes = Vec::new();
    let mut cur = fault.child("Code");
    while let Some(c) = cur {
        if let Some(v) = c.text_at(&["Value"]) {
            codes.push(v);
        }
        cur = c.child("Subcode");
    }
    // SOAP 1.1 style.
    if let Some(v) = fault.text_at(&["faultcode"]) {
        codes.push(v);
    }
    let reason = fault
        .path(&["Reason", "Text"])
        .or_else(|| fault.child("faultstring"))
        .map(|e| e.text.trim().to_owned())
        .unwrap_or_default();
    let auth =
        codes.iter().any(|c| c.ends_with("NotAuthorized") || c.ends_with("FailedAuthentication"))
            || reason.to_ascii_lowercase().contains("not authorized");
    (format!("SOAP fault {}: {reason}", codes.join("/")), auth)
}

/// `true` if `a` and `b` name the same host (case-insensitively).
fn same_host(a: &Url, b: &Url) -> bool {
    match (a.host_str(), b.host_str()) {
        (Some(x), Some(y)) => x.eq_ignore_ascii_case(y),
        _ => false,
    }
}

/// Replaces the host (and port) of a service address that names another
/// host than the device URL (cameras behind NAT report internal
/// addresses).
fn fix_xaddr(xaddr: &str, device: &Url) -> Option<Url> {
    let mut u = Url::parse(xaddr.trim()).ok()?;
    if !same_host(&u, device) {
        u.set_host(device.host_str()).ok()?;
        u.set_port(device.port()).ok()?;
    }
    Some(u)
}

fn codec_name(enc: &str) -> String {
    match enc.to_ascii_uppercase().as_str() {
        "H264" => "h264".into(),
        "H265" | "HEVC" => "h265".into(),
        "JPEG" | "MJPEG" => "mjpeg".into(),
        other => other.to_ascii_lowercase(),
    }
}

fn parse_profile(p: &Element, media: u8) -> Profile {
    let enc = match media {
        2 => p.path(&["Configurations", "VideoEncoder"]),
        _ => p.child("VideoEncoderConfiguration"),
    };
    let num = |e: &Element, path: &[&str]| e.text_at(path).and_then(|t| t.parse::<f64>().ok());
    Profile {
        token: p.attr("token").unwrap_or_default().to_owned(),
        name: p.text_at(&["Name"]).unwrap_or_default(),
        codec: enc.and_then(|e| e.text_at(&["Encoding"])).map(|c| codec_name(&c)),
        width: enc.and_then(|e| num(e, &["Resolution", "Width"])).map(|v| v as u32),
        height: enc.and_then(|e| num(e, &["Resolution", "Height"])).map(|v| v as u32),
        fps: enc.and_then(|e| num(e, &["RateControl", "FrameRateLimit"])),
        stream_uri: None,
        media,
    }
}

impl Client {
    /// Connects to the device service at `device_url` (`http://host[:port]`,
    /// the path defaults to `/onvif/device_service`): reads the device
    /// clock, then the media service addresses. Uses the default
    /// [`ClientOptions`] (no HTTP Basic over plain `http://`).
    pub async fn connect(
        device_url: &str,
        username: Option<&str>,
        password: Option<&str>,
    ) -> Result<Self> {
        Self::connect_with(device_url, username, password, ClientOptions::default()).await
    }

    /// [`Client::connect`] with options.
    pub async fn connect_with(
        device_url: &str,
        username: Option<&str>,
        password: Option<&str>,
        opts: ClientOptions,
    ) -> Result<Self> {
        let mut url = Url::parse(device_url)
            .map_err(|e| OnvifError::new(format!("invalid device url {device_url:?}: {e}")))?;
        if url.path().is_empty() || url.path() == "/" {
            url.set_path(DEFAULT_PATH);
        }
        let mut c = Client {
            device_url: url,
            username: username.filter(|u| !u.is_empty()).map(str::to_owned),
            password: password.unwrap_or_default().to_owned(),
            clock_offset: 0,
            media1: None,
            media2: None,
            auth: Mutex::new(AuthCtx { mode: AuthMode::WsSecurity, http: None }),
            opts,
        };
        match c.system_time().await {
            Ok(t) => {
                c.clock_offset = t - now_unix();
                if c.clock_offset.abs() > 5 {
                    tracing::debug!(
                        "onvif {}: device clock offset {} s",
                        c.device_url,
                        c.clock_offset
                    );
                }
            }
            Err(e) => tracing::debug!("onvif {}: GetSystemDateAndTime: {e}", c.device_url),
        }
        c.load_services().await?;
        Ok(c)
    }

    /// Device clock minus local clock in seconds (applied to WS-Security
    /// timestamps).
    pub fn clock_offset(&self) -> i64 {
        self.clock_offset
    }

    /// `true` if the device has a Media2 service.
    pub fn has_media2(&self) -> bool {
        self.media2.is_some()
    }

    async fn load_services(&mut self) -> Result<()> {
        let body = "<tds:GetServices><tds:IncludeCapability>false</tds:IncludeCapability></tds:GetServices>";
        let dev = self.device_url.clone();
        match self.call(&dev, &format!("{NS_DEVICE}/GetServices"), body).await {
            Ok(resp) => {
                for s in resp.children_named("Service") {
                    let ns = s.text_at(&["Namespace"]).unwrap_or_default();
                    let Some(x) = s.text_at(&["XAddr"]).and_then(|x| fix_xaddr(&x, &dev)) else {
                        continue;
                    };
                    match ns.as_str() {
                        NS_MEDIA1 => self.media1 = Some(x),
                        NS_MEDIA2 => self.media2 = Some(x),
                        _ => {}
                    }
                }
            }
            Err(e) if e.is_auth() => return Err(e),
            Err(e) => tracing::debug!("onvif {dev}: GetServices: {e}; trying GetCapabilities"),
        }
        if self.media1.is_none() && self.media2.is_none() {
            let body =
                "<tds:GetCapabilities><tds:Category>All</tds:Category></tds:GetCapabilities>";
            let resp = self.call(&dev, &format!("{NS_DEVICE}/GetCapabilities"), body).await?;
            self.media1 = resp
                .find("Capabilities")
                .and_then(|c| c.text_at(&["Media", "XAddr"]))
                .and_then(|x| fix_xaddr(&x, &dev));
        }
        if self.media1.is_none() && self.media2.is_none() {
            return Err(OnvifError::new(format!("{dev}: the device has no media service")));
        }
        Ok(())
    }

    /// `GetSystemDateAndTime` (unauthenticated) as Unix seconds (UTC).
    async fn system_time(&self) -> Result<i64> {
        let body = "<tds:GetSystemDateAndTime/>";
        let resp = self
            .post_soap(
                &self.device_url,
                &format!("{NS_DEVICE}/GetSystemDateAndTime"),
                &envelope("", body),
                None,
            )
            .await?;
        let root = parse_soap(&resp)?;
        let dt = root
            .find("UTCDateTime")
            .or_else(|| root.find("LocalDateTime"))
            .ok_or_else(|| OnvifError::new("GetSystemDateAndTime: no date"))?;
        date_time_to_unix(dt).ok_or_else(|| OnvifError::new("GetSystemDateAndTime: bad date"))
    }

    /// `GetDeviceInformation`.
    pub async fn device_information(&self) -> Result<DeviceInfo> {
        let r = self
            .call(
                &self.device_url,
                &format!("{NS_DEVICE}/GetDeviceInformation"),
                "<tds:GetDeviceInformation/>",
            )
            .await?;
        let t = |n: &str| r.text_at(&[n]).unwrap_or_default();
        Ok(DeviceInfo {
            manufacturer: t("Manufacturer"),
            model: t("Model"),
            firmware_version: t("FirmwareVersion"),
            serial_number: t("SerialNumber"),
            hardware_id: t("HardwareId"),
        })
    }

    /// Media profiles: Media2 when available (falling back on Media1 if
    /// Media2 fails).
    pub async fn profiles(&self) -> Result<Vec<Profile>> {
        if let Some(m2) = &self.media2 {
            let body = "<tr2:GetProfiles><tr2:Type>VideoEncoder</tr2:Type></tr2:GetProfiles>";
            match self.call(m2, &format!("{NS_MEDIA2}/GetProfiles"), body).await {
                Ok(r) => {
                    return Ok(r.children_named("Profiles").map(|p| parse_profile(p, 2)).collect());
                }
                Err(e) if self.media1.is_none() || e.is_auth() => return Err(e),
                Err(e) => tracing::debug!("onvif: Media2 GetProfiles: {e}; using Media1"),
            }
        }
        let m1 = self.media1.as_ref().ok_or_else(|| OnvifError::new("no media service"))?;
        let r = self.call(m1, &format!("{NS_MEDIA1}/GetProfiles"), "<trt:GetProfiles/>").await?;
        Ok(r.children_named("Profiles").map(|p| parse_profile(p, 1)).collect())
    }

    /// `GetStreamUri` (RTSP, RTP unicast) of a profile.
    pub async fn stream_uri(&self, profile: &Profile) -> Result<String> {
        let token = escape(&profile.token);
        let (url, action, body, path): (_, _, _, &[&str]) = match (&self.media2, &self.media1) {
            (Some(m2), _) if profile.media == 2 => (
                m2,
                format!("{NS_MEDIA2}/GetStreamUri"),
                format!(
                    "<tr2:GetStreamUri><tr2:Protocol>RTSP</tr2:Protocol><tr2:ProfileToken>{token}</tr2:ProfileToken></tr2:GetStreamUri>"
                ),
                &["Uri"],
            ),
            (_, Some(m1)) => (
                m1,
                format!("{NS_MEDIA1}/GetStreamUri"),
                format!(
                    "<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream><tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup><trt:ProfileToken>{token}</trt:ProfileToken></trt:GetStreamUri>"
                ),
                &["MediaUri", "Uri"],
            ),
            _ => return Err(OnvifError::new("no media service for this profile")),
        };
        let r = self.call(url, &action, &body).await?;
        r.text_at(path).ok_or_else(|| OnvifError::new("GetStreamUri: no Uri in the response"))
    }

    /// Fills `stream_uri` of every profile with a video encoder.
    pub async fn fill_stream_uris(&self, profiles: &mut [Profile]) -> Result<()> {
        for p in profiles.iter_mut().filter(|p| p.codec.is_some()) {
            p.stream_uri = Some(self.stream_uri(p).await?);
        }
        Ok(())
    }

    /// One SOAP call with authentication; returns the first element of the
    /// response body.
    async fn call(&self, url: &Url, action: &str, body: &str) -> Result<Element> {
        let Some(user) = self.username.clone() else {
            let resp = self.post_soap(url, action, &envelope("", body), None).await?;
            if resp.status == 401 {
                return Err(OnvifError::auth(format!(
                    "{url}: authentication required (no credentials given)"
                )));
            }
            return soap_body(&resp);
        };
        let target = http::request_target(url);
        let mut last_err = None;
        for _ in 0..4 {
            let (mode, authz) = {
                let mut a = self.auth.lock().unwrap_or_else(|e| e.into_inner());
                let authz = if a.mode == AuthMode::WsSecurity {
                    None
                } else {
                    a.http.as_mut().and_then(|h| h.authorization("POST", &target))
                };
                (a.mode, authz)
            };
            let header = if mode == AuthMode::Http {
                String::new()
            } else {
                let created = format_utc(now_unix() + self.clock_offset);
                ws_security_header(&user, &self.password, &random_bytes::<16>(), &created)
            };
            let resp = self.post_soap(url, action, &envelope(&header, body), authz).await?;
            if resp.status == 401 {
                let Some(ch) = best_challenge(resp.headers_named("WWW-Authenticate")) else {
                    return Err(OnvifError::auth(format!("{url}: 401 Unauthorized")));
                };
                if matches!(ch, Challenge::Basic)
                    && url.scheme() == "http"
                    && !self.opts.allow_basic_over_http
                {
                    return Err(OnvifError::new(format!(
                        "{url}: the device only accepts HTTP Basic authentication, which would \
                         send the password in clear text over http://; refusing (set \
                         allow_basic_over_http to allow it)"
                    )));
                }
                let mut a = self.auth.lock().unwrap_or_else(|e| e.into_inner());
                let had = a.http.as_ref().is_some_and(AuthState::has_challenge);
                if had && mode != AuthMode::WsSecurity && last_err.is_some() {
                    return Err(OnvifError::auth(format!(
                        "{url}: credentials rejected (HTTP 401)"
                    )));
                }
                a.http
                    .get_or_insert_with(|| AuthState::new(&user, &self.password))
                    .set_challenge(ch);
                if a.mode == AuthMode::WsSecurity {
                    a.mode = AuthMode::Http;
                }
                last_err = Some(OnvifError::auth(format!("{url}: 401 Unauthorized")));
                continue;
            }
            match soap_body(&resp) {
                Err(e) if e.is_auth() && mode == AuthMode::Http => {
                    // HTTP auth passed but the service wants WS-Security too.
                    self.auth.lock().unwrap_or_else(|e| e.into_inner()).mode = AuthMode::Both;
                    last_err = Some(e);
                }
                Err(e) if e.is_auth() => {
                    return Err(OnvifError::auth(format!(
                        "{e} (check the user name, password and the camera's clock)"
                    )));
                }
                other => return other,
            }
        }
        Err(last_err.unwrap_or_else(|| OnvifError::auth("not authorized")))
    }

    async fn post_soap(
        &self,
        url: &Url,
        action: &str,
        env: &str,
        authz: Option<String>,
    ) -> Result<http::HttpResponse> {
        let mut headers = vec![(
            "Content-Type",
            format!("application/soap+xml; charset=utf-8; action=\"{action}\""),
        )];
        if let Some(a) = authz {
            headers.push(("Authorization", a));
        }
        http::post(url, &headers, env.as_bytes(), REQUEST_TIMEOUT).await.map_err(OnvifError::new)
    }
}

/// A `tt:DateTime` (`Date/Year|Month|Day`, `Time/Hour|Minute|Second`) as
/// Unix seconds; `None` if a field is missing or out of range.
fn date_time_to_unix(dt: &Element) -> Option<i64> {
    let n = |p: &[&str]| dt.text_at(p).and_then(|t| t.parse::<i64>().ok());
    let (y, mo, d) = (n(&["Date", "Year"])?, n(&["Date", "Month"])?, n(&["Date", "Day"])?);
    let (h, mi, s) = (
        n(&["Time", "Hour"]).unwrap_or(0),
        n(&["Time", "Minute"]).unwrap_or(0),
        n(&["Time", "Second"]).unwrap_or(0),
    );
    if !(1..=9999).contains(&y)
        || !(1..=12).contains(&mo)
        || !(1..=31).contains(&d)
        || !(0..=23).contains(&h)
        || !(0..=59).contains(&mi)
        || !(0..=60).contains(&s)
    {
        return None;
    }
    days_from_civil(y, mo as u32, d as u32).checked_mul(86_400)?.checked_add(h * 3600 + mi * 60 + s)
}

fn parse_soap(resp: &http::HttpResponse) -> Result<Element> {
    let text = String::from_utf8_lossy(&resp.body);
    match xml::parse(&text) {
        Ok(root) => Ok(root),
        Err(e) if resp.status != 200 => Err(OnvifError::new(format!("HTTP {}: {e}", resp.status))),
        Err(e) => Err(OnvifError::new(format!("invalid SOAP response: {e}"))),
    }
}

/// First element of the SOAP body, or the fault as an error.
fn soap_body(resp: &http::HttpResponse) -> Result<Element> {
    let root = parse_soap(resp)?;
    let body = root
        .find("Body")
        .ok_or_else(|| OnvifError::new(format!("HTTP {}: no SOAP body", resp.status)))?;
    if let Some(f) = body.child("Fault") {
        let (msg, auth) = fault_text(f);
        return Err(if auth { OnvifError::auth(msg) } else { OnvifError::new(msg) });
    }
    if resp.status != 200 {
        return Err(OnvifError::new(format!("HTTP {}", resp.status)));
    }
    body.children.first().cloned().ok_or_else(|| OnvifError::new("empty SOAP body"))
}

/// Probes the network (see [`DiscoverOptions`]) and returns the devices
/// that answered. With credentials, every device is also queried
/// concurrently; failures end up in [`OnvifDevice::error`].
pub async fn discover(opts: &DiscoverOptions) -> std::io::Result<Vec<OnvifDevice>> {
    let mut devices = discovery::probe(opts).await?;
    if let Some(user) = opts.username.as_deref().filter(|u| !u.is_empty()) {
        let pass = opts.password.as_deref().unwrap_or_default();
        let copts = ClientOptions::default().allow_basic_over_http(opts.allow_basic_over_http);
        let queries = devices.iter().map(|d| async move {
            // Prefer an IPv4 http:// service address.
            let x = d
                .xaddrs
                .iter()
                .find(|x| x.starts_with("http://") && !x.contains('['))
                .or_else(|| d.xaddrs.iter().find(|x| x.starts_with("http://")))
                .or(d.xaddrs.first());
            let Some(x) = x else { return Err(OnvifError::new("no service address")) };
            let q = query_device_with(x, user, pass, copts);
            match tokio::time::timeout(Duration::from_secs(20), q).await {
                Ok(r) => r,
                Err(_) => Err(OnvifError::new("timed out")),
            }
        });
        let results = futures::future::join_all(queries).await;
        for (d, r) in devices.iter_mut().zip(results) {
            match r {
                Ok((info, profiles)) => {
                    d.info = Some(info);
                    d.profiles = profiles;
                }
                Err(e) => d.error = Some(e.to_string()),
            }
        }
    }
    Ok(devices)
}

/// Device information and profiles (with stream URIs) of one device.
pub async fn query_device(
    xaddr: &str,
    user: &str,
    pass: &str,
) -> Result<(DeviceInfo, Vec<Profile>)> {
    query_device_with(xaddr, user, pass, ClientOptions::default()).await
}

/// [`query_device`] with client options.
pub async fn query_device_with(
    xaddr: &str,
    user: &str,
    pass: &str,
    opts: ClientOptions,
) -> Result<(DeviceInfo, Vec<Profile>)> {
    let c = Client::connect_with(xaddr, Some(user), Some(pass), opts).await?;
    let info = c.device_information().await?;
    let mut profiles = c.profiles().await?;
    c.fill_stream_uris(&mut profiles).await?;
    Ok((info, profiles))
}

/// An `onvif://` source URL, parsed.
#[derive(Clone, PartialEq, Eq)]
pub struct OnvifUrl {
    /// Device service URL (`http://host:port/onvif/device_service`).
    pub device_url: String,
    /// User name.
    pub username: Option<String>,
    /// Password.
    pub password: Option<String>,
    /// Profile token or index (`profile=`); default: the first video profile.
    pub profile: Option<String>,
    /// `allow_basic_over_http=1`: see [`ClientOptions::allow_basic_over_http`].
    pub allow_basic_over_http: bool,
}

impl std::fmt::Debug for OnvifUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnvifUrl")
            .field("device_url", &self.device_url)
            .field("username", &self.username)
            .field("password", &self.password.as_ref().map(|_| "<redacted>"))
            .field("profile", &self.profile)
            .field("allow_basic_over_http", &self.allow_basic_over_http)
            .finish()
    }
}

impl OnvifUrl {
    /// Parses `onvif://[user:pass@]host[:port][/device/service/path][?profile=<token|index>][&allow_basic_over_http=1]`.
    pub fn parse(s: &str) -> Result<Self> {
        let u = Url::parse(s).map_err(|e| OnvifError::new(format!("invalid onvif url: {e}")))?;
        if !u.scheme().eq_ignore_ascii_case("onvif") {
            return Err(OnvifError::new("onvif url must start with onvif://"));
        }
        let host = u
            .host_str()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| OnvifError::new("onvif url without host"))?;
        let mut device = format!("http://{host}");
        if let Some(p) = u.port() {
            device.push_str(&format!(":{p}"));
        }
        let path = u.path();
        device.push_str(if path.is_empty() || path == "/" { DEFAULT_PATH } else { path });
        let mut profile = None;
        let mut allow_basic_over_http = false;
        for (k, v) in u.query_pairs() {
            match &*k {
                "profile" => profile = Some(v.into_owned()).filter(|p| !p.is_empty()),
                "allow_basic_over_http" => {
                    allow_basic_over_http = match &*v {
                        "1" | "true" | "yes" | "on" => true,
                        "0" | "false" | "no" | "off" => false,
                        other => {
                            return Err(OnvifError::new(format!(
                                "allow_basic_over_http: expected 1 or 0, got {other:?}"
                            )));
                        }
                    }
                }
                other => {
                    return Err(OnvifError::new(format!("unknown onvif url parameter {other:?}")));
                }
            }
        }
        Ok(Self {
            device_url: device,
            username: (!u.username().is_empty()).then(|| percent_decode(u.username())),
            password: u.password().map(percent_decode),
            profile,
            allow_basic_over_http,
        })
    }
}

/// Picks a profile by token, then by index; default: the first profile
/// with a video encoder.
pub fn select_profile<'a>(profiles: &'a [Profile], want: Option<&str>) -> Result<&'a Profile> {
    let video = || profiles.iter().find(|p| p.codec.is_some()).or(profiles.first());
    match want {
        None => video().ok_or_else(|| OnvifError::new("the device has no media profile")),
        Some(w) => profiles
            .iter()
            .find(|p| p.token == w)
            .or_else(|| w.parse::<usize>().ok().and_then(|i| profiles.get(i)))
            .ok_or_else(|| {
                let list: Vec<String> = profiles
                    .iter()
                    .enumerate()
                    .map(|(i, p)| format!("{i}: {} ({})", p.token, p.name))
                    .collect();
                OnvifError::new(format!("no profile {w:?}; available: {}", list.join(", ")))
            }),
    }
}

/// Adds `user:pass@` to `uri` unless it already has a user name.
pub fn inject_credentials(uri: &str, user: Option<&str>, pass: Option<&str>) -> String {
    let Some(user) = user.filter(|u| !u.is_empty()) else { return uri.to_owned() };
    let Some(scheme_end) = uri.find("://") else { return uri.to_owned() };
    let auth_start = scheme_end + 3;
    let auth_end = uri[auth_start..].find(['/', '?', '#']).map_or(uri.len(), |i| auth_start + i);
    if uri[auth_start..auth_end].contains('@') {
        return uri.to_owned();
    }
    let mut cred = encode_userinfo(user);
    if let Some(p) = pass {
        cred.push(':');
        cred.push_str(&encode_userinfo(p));
    }
    format!("{}{cred}@{}", &uri[..auth_start], &uri[auth_start..])
}

/// A resolved `onvif://` source.
#[derive(Clone, PartialEq)]
pub struct Resolved {
    /// RTSP URI, with the ONVIF credentials added if it had none and it
    /// names the device's own host.
    pub uri: String,
    /// The selected profile.
    pub profile: Profile,
    /// `false` if the camera's URI names another host than the ONVIF
    /// device: no credentials were added, and callers should not send
    /// the camera's credentials there either.
    pub same_host: bool,
}

impl std::fmt::Debug for Resolved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resolved")
            .field("profile", &self.profile)
            .field("same_host", &self.same_host)
            .finish_non_exhaustive()
    }
}

/// `true` if the stream URI `uri` names the host of `device`.
fn uri_on_device(uri: &str, device: &Url) -> bool {
    Url::parse(uri.trim()).is_ok_and(|u| same_host(&u, device))
}

/// Resolves an `onvif://` URL to the RTSP URI of the selected profile.
/// `username`/`password` override the URL's credentials.
pub async fn resolve(
    url: &str,
    username: Option<&str>,
    password: Option<&str>,
) -> Result<Resolved> {
    let o = OnvifUrl::parse(url)?;
    let user = username.or(o.username.as_deref());
    let pass = password.or(o.password.as_deref());
    let opts = ClientOptions::default().allow_basic_over_http(o.allow_basic_over_http);
    let c = Client::connect_with(&o.device_url, user, pass, opts).await?;
    let profiles = c.profiles().await?;
    let mut profile = select_profile(&profiles, o.profile.as_deref())?.clone();
    let uri = c.stream_uri(&profile).await?;
    profile.stream_uri = Some(uri.clone());
    let same_host = uri_on_device(&uri, &c.device_url);
    if !same_host && user.is_some_and(|u| !u.is_empty()) {
        tracing::warn!(
            "onvif {}: the stream URI {} names another host than the device; not sending \
             the camera's credentials there (put them in the stream's RTSP URL if that is \
             intended)",
            c.device_url,
            crate::redact_url(&uri)
        );
    }
    let uri = if same_host { inject_credentials(&uri, user, pass) } else { uri };
    Ok(Resolved { uri, profile, same_host })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_security_digest() {
        // Known vector: Base64(SHA1(nonce + created + password)).
        let nonce = b"0123456789abcdef";
        let h = ws_security_header("admin", "pass<&>", nonce, "2024-01-02T03:04:05Z");
        let mut s = Sha1::new();
        s.update(b"0123456789abcdef2024-01-02T03:04:05Zpass<&>");
        let want = base64::engine::general_purpose::STANDARD.encode(s.finalize());
        assert!(h.contains(&format!("#PasswordDigest\">{want}</wsse:Password>")), "{h}");
        assert!(h.contains("<wsse:Nonce EncodingType=\"http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary\">MDEyMzQ1Njc4OWFiY2RlZg==</wsse:Nonce>"));
        assert!(h.contains("<wsu:Created>2024-01-02T03:04:05Z</wsu:Created>"));
        // Well-formed inside an envelope.
        let root = xml::parse(&envelope(&h, "<tds:GetDeviceInformation/>")).unwrap();
        assert_eq!(root.find("Username").unwrap().text, "admin");
    }

    #[test]
    fn onvif_urls() {
        let o = OnvifUrl::parse("onvif://adm%40in:p%3Ass@cam.local:8080/?profile=sub").unwrap();
        assert_eq!(o.device_url, "http://cam.local:8080/onvif/device_service");
        assert_eq!(o.username.as_deref(), Some("adm@in"));
        assert_eq!(o.password.as_deref(), Some("p:ss"));
        assert_eq!(o.profile.as_deref(), Some("sub"));
        assert!(!format!("{o:?}").contains("p:ss"));
        let o = OnvifUrl::parse("onvif://10.0.0.5/onvif/device").unwrap();
        assert_eq!(o.device_url, "http://10.0.0.5/onvif/device");
        assert!(o.username.is_none() && o.profile.is_none());
        assert!(OnvifUrl::parse("onvif://h/?bogus=1").is_err());
        assert!(!OnvifUrl::parse("onvif://h/").unwrap().allow_basic_over_http);
        let o = OnvifUrl::parse("onvif://h/?profile=1&allow_basic_over_http=1").unwrap();
        assert!(o.allow_basic_over_http && o.profile.as_deref() == Some("1"));
        assert!(OnvifUrl::parse("onvif://h/?allow_basic_over_http=maybe").is_err());
        assert!(OnvifUrl::parse("rtsp://h/").is_err());
    }

    #[test]
    fn credentials_and_profiles() {
        assert_eq!(
            inject_credentials(
                "rtsp://10.0.0.5:554/Streaming/101?transportmode=unicast",
                Some("a@b"),
                Some("p/w")
            ),
            "rtsp://a%40b:p%2Fw@10.0.0.5:554/Streaming/101?transportmode=unicast"
        );
        assert_eq!(inject_credentials("rtsp://u:p@h/s", Some("x"), Some("y")), "rtsp://u:p@h/s");
        assert_eq!(inject_credentials("rtsp://h/s", None, Some("y")), "rtsp://h/s");
        assert_eq!(inject_credentials("rtsp://h", Some("u"), None), "rtsp://u@h");
        let p = |t: &str, codec: Option<&str>| Profile {
            token: t.into(),
            codec: codec.map(str::to_owned),
            ..Default::default()
        };
        let list = [p("audio", None), p("main", Some("h264")), p("sub", Some("h264"))];
        assert_eq!(select_profile(&list, None).unwrap().token, "main");
        assert_eq!(select_profile(&list, Some("sub")).unwrap().token, "sub");
        assert_eq!(select_profile(&list, Some("2")).unwrap().token, "sub");
        let e = select_profile(&list, Some("9")).unwrap_err().to_string();
        assert!(e.contains("1: main"), "{e}");
        assert!(select_profile(&[], None).is_err());
    }

    #[test]
    fn profiles_media1_and_media2() {
        let m1 = r#"<s:Envelope xmlns:s="x"><s:Body><trt:GetProfilesResponse>
<trt:Profiles token="Profile_1" fixed="true"><tt:Name>mainStream</tt:Name>
<tt:VideoEncoderConfiguration token="VE1"><tt:Name>VE</tt:Name><tt:Encoding>H264</tt:Encoding>
<tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:Resolution>
<tt:RateControl><tt:FrameRateLimit>25</tt:FrameRateLimit><tt:BitrateLimit>4096</tt:BitrateLimit></tt:RateControl>
</tt:VideoEncoderConfiguration></trt:Profiles></trt:GetProfilesResponse></s:Body></s:Envelope>"#;
        let root = xml::parse(m1).unwrap();
        let p = parse_profile(root.find("Profiles").unwrap(), 1);
        assert_eq!(
            (p.token.as_str(), p.name.as_str(), p.codec.as_deref(), p.width, p.height, p.fps),
            ("Profile_1", "mainStream", Some("h264"), Some(1920), Some(1080), Some(25.0))
        );
        let m2 = r#"<s:Envelope xmlns:s="x"><s:Body><tr2:GetProfilesResponse>
<tr2:Profiles token="P2" fixed="true"><tr2:Name>sub</tr2:Name><tr2:Configurations>
<tr2:VideoEncoder token="VE2" GovLength="50" Profile="Main"><tt:Name>VE2</tt:Name><tt:Encoding>H265</tt:Encoding>
<tt:Resolution><tt:Width>640</tt:Width><tt:Height>360</tt:Height></tt:Resolution>
<tt:RateControl ConstantBitRate="false"><tt:FrameRateLimit>12.5</tt:FrameRateLimit></tt:RateControl>
</tr2:VideoEncoder></tr2:Configurations></tr2:Profiles></tr2:GetProfilesResponse></s:Body></s:Envelope>"#;
        let root = xml::parse(m2).unwrap();
        let p = parse_profile(root.find("Profiles").unwrap(), 2);
        assert_eq!(
            (p.codec.as_deref(), p.width, p.fps, p.media),
            (Some("h265"), Some(640), Some(12.5), 2)
        );
    }

    #[test]
    fn faults_and_xaddrs() {
        let f = r#"<s:Envelope xmlns:s="x"><s:Body><s:Fault><s:Code><s:Value>s:Sender</s:Value>
<s:Subcode><s:Value>ter:NotAuthorized</s:Value></s:Subcode></s:Code>
<s:Reason><s:Text xml:lang="en">Sender not Authorized</s:Text></s:Reason></s:Fault></s:Body></s:Envelope>"#;
        let resp = http::HttpResponse { status: 400, headers: vec![], body: f.as_bytes().to_vec() };
        let e = soap_body(&resp).unwrap_err();
        assert!(e.is_auth() && e.to_string().contains("ter:NotAuthorized"), "{e}");
        let dev = Url::parse("http://203.0.113.7:8080/onvif/device_service").unwrap();
        assert_eq!(
            fix_xaddr("http://192.168.1.10/onvif/Media", &dev).unwrap().as_str(),
            "http://203.0.113.7:8080/onvif/Media"
        );
        assert_eq!(
            fix_xaddr("http://203.0.113.7:8999/onvif/Media", &dev).unwrap().as_str(),
            "http://203.0.113.7:8999/onvif/Media"
        );
        assert!(uri_on_device("rtsp://203.0.113.7:554/s", &dev));
        assert!(uri_on_device("rtsp://u:p@203.0.113.7/s", &dev));
        assert!(!uri_on_device("rtsp://192.168.1.10:554/s", &dev));
        assert!(!uri_on_device("rtsp://evil.example/s", &dev));
        assert!(!uri_on_device("not a url", &dev));
        let named = Url::parse("http://Cam.Local/onvif/device_service").unwrap();
        assert!(uri_on_device("rtsp://cam.local/s", &named));
    }

    #[test]
    fn clock_parsing_is_bounded() {
        let dt = |y: &str, mo: &str, d: &str, h: &str, mi: &str, s: &str| {
            let doc = format!(
                "<UTCDateTime><Time><Hour>{h}</Hour><Minute>{mi}</Minute><Second>{s}</Second></Time><Date><Year>{y}</Year><Month>{mo}</Month><Day>{d}</Day></Date></UTCDateTime>"
            );
            date_time_to_unix(&xml::parse(&doc).unwrap())
        };
        assert_eq!(dt("1970", "1", "1", "0", "0", "0"), Some(0));
        assert_eq!(dt("2024", "1", "2", "3", "4", "5"), Some(1_704_164_645));
        let max = i64::MAX.to_string();
        let min = i64::MIN.to_string();
        for bad in [
            dt(&max, "1", "1", "0", "0", "0"),
            dt(&min, "1", "1", "0", "0", "0"),
            dt("2024", "1", "1", &max, "0", "0"),
            dt("2024", "1", "1", "0", &min, "0"),
            dt("2024", "1", "1", "0", "0", &max),
            dt("2024", "13", "1", "0", "0", "0"),
            dt("2024", "1", "1", "24", "0", "0"),
            dt("0", "1", "1", "0", "0", "0"),
            dt("2024", "x", "1", "0", "0", "0"),
        ] {
            assert_eq!(bad, None);
        }
    }
}
