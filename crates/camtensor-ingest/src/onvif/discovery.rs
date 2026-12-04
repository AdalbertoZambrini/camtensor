//! WS-Discovery (2005/04, as used by ONVIF): one `Probe` for
//! `dn:NetworkVideoTransmitter`, then `ProbeMatches` are collected until
//! the timeout.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use tokio::net::UdpSocket;
use tokio::time::Instant;

use super::{DiscoverOptions, OnvifDevice};
use crate::util::{percent_decode, uuid_v4};
use crate::xml;

/// The WS-Discovery multicast group and port.
pub const MULTICAST_ADDR: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(239, 255, 255, 250)), 3702);

pub(crate) fn probe_message(message_id: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing" xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><s:Header><a:MessageID>uuid:{message_id}</a:MessageID><a:To s:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To><a:Action s:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action></s:Header><s:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></s:Body></s:Envelope>"#
    )
}

/// Value of an `onvif://www.onvif.org/<kind>/<value>` scope.
fn scope_value(scopes: &[String], kind: &str) -> Option<String> {
    let prefix = format!("onvif://www.onvif.org/{kind}/");
    scopes
        .iter()
        .find_map(|s| s.strip_prefix(&prefix))
        .map(|v| percent_decode(v).replace('_', " ").trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Parses a `ProbeMatches` message; returns the devices it lists.
/// `relates_to`: the probe's message ID (answers without a matching
/// `RelatesTo` are ignored).
pub(crate) fn parse_probe_matches(doc: &str, relates_to: &str) -> Vec<OnvifDevice> {
    let Ok(root) = xml::parse(doc) else { return Vec::new() };
    let header = root.child("Header");
    match header.and_then(|h| h.child("RelatesTo")) {
        Some(got) if got.text.trim() == relates_to => {}
        _ => return Vec::new(),
    }
    let Some(matches) = root.find("ProbeMatches") else { return Vec::new() };
    matches
        .children_named("ProbeMatch")
        .filter_map(|m| {
            let words = |name: &str| -> Vec<String> {
                m.child(name)
                    .map(|e| e.text.split_whitespace().map(str::to_owned).collect())
                    .unwrap_or_default()
            };
            let xaddrs = words("XAddrs");
            let scopes = words("Scopes");
            let types = words("Types");
            let endpoint =
                m.path(&["EndpointReference", "Address"]).map(|a| a.text.trim().to_owned());
            if xaddrs.is_empty() {
                return None;
            }
            Some(OnvifDevice {
                endpoint: endpoint.unwrap_or_else(|| xaddrs[0].clone()),
                address: first_host(&xaddrs),
                name: scope_value(&scopes, "name"),
                hardware: scope_value(&scopes, "hardware"),
                location: scope_value(&scopes, "location"),
                types,
                xaddrs,
                scopes,
                ..Default::default()
            })
        })
        .collect()
}

/// Host of the first parsable service address.
fn first_host(xaddrs: &[String]) -> String {
    xaddrs
        .iter()
        .find_map(|x| url::Url::parse(x).ok().and_then(|u| u.host_str().map(str::to_owned)))
        .unwrap_or_default()
}

/// The IP address a service address names (`None` for host names).
fn xaddr_ip(xaddr: &str) -> Option<IpAddr> {
    match url::Url::parse(xaddr).ok()?.host()? {
        url::Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
        url::Host::Ipv6(ip) => Some(IpAddr::V6(ip).to_canonical()),
        url::Host::Domain(_) => None,
    }
}

/// Whether an answer from `from` is accepted: always after a multicast
/// probe, otherwise only from one of the unicast targets.
fn accept_sender(from: IpAddr, targets: &[SocketAddr]) -> bool {
    targets.is_empty()
        || targets.iter().any(|t| t.ip().is_multicast() || t.ip().to_canonical() == from)
}

/// Keeps the service addresses that name the answer's sender (`from`), so
/// that a spoofed answer cannot direct credentialed queries to another
/// host. Returns `false` if none is left.
fn restrict_to_sender(d: &mut OnvifDevice, from: IpAddr) -> bool {
    let before = d.xaddrs.len();
    d.xaddrs.retain(|x| xaddr_ip(x) == Some(from));
    if d.xaddrs.len() != before {
        tracing::debug!(
            "ws-discovery: {}: ignoring {} service address(es) not on {from}",
            d.endpoint,
            before - d.xaddrs.len()
        );
    }
    d.address = first_host(&d.xaddrs);
    !d.xaddrs.is_empty()
}

/// Sends one probe to every target and collects answers until the timeout.
pub(crate) async fn probe(opts: &DiscoverOptions) -> std::io::Result<Vec<OnvifDevice>> {
    let bind = SocketAddr::new(opts.bind.unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED)), 0);
    let sock = UdpSocket::bind(bind).await?;
    let message_id = uuid_v4();
    let msg = probe_message(&message_id);
    let targets: Vec<SocketAddr> =
        if opts.targets.is_empty() { vec![MULTICAST_ADDR] } else { opts.targets.clone() };
    let mut sent = 0;
    let mut last_err = None;
    for t in &targets {
        match sock.send_to(msg.as_bytes(), t).await {
            Ok(_) => sent += 1,
            Err(e) => {
                tracing::debug!("ws-discovery probe to {t} failed: {e}");
                last_err = Some(e);
            }
        }
    }
    if sent == 0 {
        return Err(last_err.unwrap_or_else(|| std::io::Error::other("no probe target")));
    }
    let relates = format!("uuid:{message_id}");
    let deadline = Instant::now() + opts.timeout;
    let mut found: HashMap<String, OnvifDevice> = HashMap::new();
    let mut order = Vec::new();
    let mut buf = vec![0u8; 65_536];
    loop {
        let (n, from) = match tokio::time::timeout_at(deadline, sock.recv_from(&mut buf)).await {
            Err(_) => break,
            // Windows reports ICMP port-unreachable of an earlier unicast
            // probe as a receive error (WSAECONNRESET): keep listening.
            Ok(Err(e)) => {
                tracing::debug!("ws-discovery receive: {e}");
                continue;
            }
            Ok(Ok(v)) => v,
        };
        let from_ip = from.ip().to_canonical();
        if !accept_sender(from_ip, &opts.targets) {
            tracing::debug!("ws-discovery: ignoring an answer from {from} (not a target)");
            continue;
        }
        let text = String::from_utf8_lossy(&buf[..n]);
        for mut d in parse_probe_matches(&text, &relates) {
            let advertised = d.xaddrs.clone();
            if !restrict_to_sender(&mut d, from_ip) {
                tracing::warn!(
                    "ws-discovery: ignoring {} from {from}: its service addresses {advertised:?} \
                     name another host",
                    d.endpoint
                );
                continue;
            }
            tracing::debug!("ws-discovery: {} at {:?} from {from}", d.endpoint, d.xaddrs);
            if let Some(prev) = found.get_mut(&d.endpoint) {
                for x in d.xaddrs {
                    if !prev.xaddrs.contains(&x) {
                        prev.xaddrs.push(x);
                    }
                }
            } else {
                order.push(d.endpoint.clone());
                found.insert(d.endpoint.clone(), d);
            }
        }
    }
    Ok(order.into_iter().filter_map(|k| found.remove(&k)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_matches() {
        let doc = r#"<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope" xmlns:wsa="http://schemas.xmlsoap.org/ws/2004/08/addressing" xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
<SOAP-ENV:Header><wsa:MessageID>uuid:1</wsa:MessageID><wsa:RelatesTo>uuid:abc</wsa:RelatesTo>
<wsa:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</wsa:Action></SOAP-ENV:Header>
<SOAP-ENV:Body><d:ProbeMatches><d:ProbeMatch>
<wsa:EndpointReference><wsa:Address>urn:uuid:4419a2e0-0000-1000-8000-001234567890</wsa:Address></wsa:EndpointReference>
<d:Types>dn:NetworkVideoTransmitter tds:Device</d:Types>
<d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/Front%20Door onvif://www.onvif.org/hardware/IPC_3000 onvif://www.onvif.org/location/country/x</d:Scopes>
<d:XAddrs>http://192.168.1.64/onvif/device_service http://[fe80::1]/onvif/device_service</d:XAddrs>
<d:MetadataVersion>1</d:MetadataVersion></d:ProbeMatch></d:ProbeMatches></SOAP-ENV:Body></SOAP-ENV:Envelope>"#;
        let d = parse_probe_matches(doc, "uuid:abc");
        assert_eq!(d.len(), 1);
        let d = &d[0];
        assert_eq!(d.endpoint, "urn:uuid:4419a2e0-0000-1000-8000-001234567890");
        assert_eq!(d.address, "192.168.1.64");
        assert_eq!(d.name.as_deref(), Some("Front Door"));
        assert_eq!(d.hardware.as_deref(), Some("IPC 3000"));
        assert_eq!(d.location.as_deref(), Some("country/x"));
        assert_eq!(d.xaddrs.len(), 2);
        assert_eq!(d.types, ["dn:NetworkVideoTransmitter", "tds:Device"]);
        assert!(parse_probe_matches(doc, "uuid:other").is_empty());
        assert!(parse_probe_matches("garbage", "uuid:abc").is_empty());
        // No RelatesTo at all (unsolicited or spoofed): ignored.
        let unrelated = doc.replace("<wsa:RelatesTo>uuid:abc</wsa:RelatesTo>", "");
        assert!(parse_probe_matches(&unrelated, "uuid:abc").is_empty());
        // A RelatesTo outside the header does not count.
        let moved = unrelated
            .replace("<d:ProbeMatch>", "<d:ProbeMatch><wsa:RelatesTo>uuid:abc</wsa:RelatesTo>");
        assert!(parse_probe_matches(&moved, "uuid:abc").is_empty());
        let probe = probe_message("x");
        assert!(xml::parse(&probe).unwrap().find("Probe").is_some());

        // Only service addresses on the sender's IP are kept.
        let mut dev = d.clone();
        assert!(restrict_to_sender(&mut dev, "192.168.1.64".parse().unwrap()));
        assert_eq!(dev.xaddrs, ["http://192.168.1.64/onvif/device_service"]);
        let mut dev = d.clone();
        assert!(restrict_to_sender(&mut dev, "fe80::1".parse().unwrap()));
        assert_eq!((dev.xaddrs.len(), dev.address.as_str()), (1, "[fe80::1]"));
        let mut dev = d.clone();
        assert!(!restrict_to_sender(&mut dev, "192.168.1.66".parse().unwrap()));
        let mut dev = d.clone();
        dev.xaddrs = vec!["http://cam.local/onvif/device_service".into()];
        assert!(!restrict_to_sender(&mut dev, "192.168.1.64".parse().unwrap()));
    }

    #[test]
    fn sender_checks() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        let sa = |s: &str| s.parse::<SocketAddr>().unwrap();
        assert!(accept_sender(ip("10.0.0.9"), &[]));
        assert!(accept_sender(ip("10.0.0.9"), &[MULTICAST_ADDR, sa("10.1.2.3:3702")]));
        assert!(accept_sender(ip("10.1.2.3"), &[sa("10.1.2.3:3702")]));
        assert!(!accept_sender(ip("10.0.0.9"), &[sa("10.1.2.3:3702")]));
        // IPv4-mapped senders (dual-stack sockets) match IPv4 targets.
        let mapped = ip("::ffff:10.1.2.3").to_canonical();
        assert!(accept_sender(mapped, &[sa("10.1.2.3:3702")]));
        assert_eq!(xaddr_ip("http://[::ffff:10.1.2.3]/x"), Some(ip("10.1.2.3")));
        assert_eq!(xaddr_ip("http://cam/x"), None);
        assert_eq!(xaddr_ip("nonsense"), None);
    }
}
