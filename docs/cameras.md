# Cameras: ONVIF and RTSPS

## Source URLs

| URL | Source |
|---|---|
| `rtsp://[user:pass@]host[:554]/path` | RTSP, TCP interleaved (default) or UDP (`transport: udp`). |
| `rtsps://[user:pass@]host[:322]/path` | RTSP over TLS, always TCP interleaved. Certificate checks: `tls` (below). |
| `onvif://user:pass@host[:80][/device/service/path]/?profile=<token\|index>[&allow_basic_over_http=1]` | An ONVIF camera: the profile's RTSP (or RTSPS) URI is looked up through the camera's media service whenever the stream connects or reconnects. |
| `file:path`, `device:name` | Video files and capture devices (see the README). |

Credentials can be embedded (percent-encoded) or given as `username` /
`password`, which take precedence.

## ONVIF

### Discovery

```bash
camtensor discover                               # WS-Discovery, 3 s
camtensor discover --user admin --timeout 5      # + profiles and stream URIs
                                                 #   (password: --password or CAMTENSOR_ONVIF_PASSWORD)
camtensor discover --target 10.1.2.3 --user admin --json   # unicast probe (other subnet)
```

```text
found 1 ONVIF device(s)

Front Door (DS-2CD2043)  192.168.1.64  urn:uuid:4419a2e0-...
  service    http://192.168.1.64/onvif/device_service
  device     Hikvision DS-2CD2043G2-I  firmware V5.7.3  serial DS-2CD...
  profile 0  Profile_1 "mainStream"  h264 1920x1080 @ 25 fps  (media2)
             rtsp://192.168.1.64:554/Streaming/Channels/101?transportmode=unicast
             onvif://admin:***@192.168.1.64/?profile=Profile_1
  profile 1  Profile_2 "subStream"  h264 640x360 @ 15 fps  (media2)
             ...
```

Python: `ct.discover_onvif(timeout=3.0, user=None, password=None,
targets=None, bind=None)` returns the same data as a list of dicts. Rust:
`camtensor::discover_onvif(&DiscoverOptions)` (blocking) or
`camtensor::onvif::discover` (async). C: `ct_discover_onvif_json(timeout_s,
user, password)`. REST: `GET /v1/discover?timeout=3`
lists devices; `POST /v1/discover` with
`{"timeout": 3, "user": "...", "password": "..."}` adds profiles and URIs
(credentials are never accepted in the URL).

Discovery sends one `Probe` for `dn:NetworkVideoTransmitter` to
`239.255.255.250:3702` and collects `ProbeMatches` until the timeout. Name,
hardware and location come from the device's `onvif://www.onvif.org/...`
scopes. On hosts with several network interfaces the operating system picks
the interface of the multicast route; use `--bind <local ip>` (Python
`bind=`) to choose one, or `--target` to probe devices directly.

Anyone on the network can answer a probe, so answers are checked before the
credentials are used: an answer must carry `RelatesTo` with our probe's
message ID, and only service addresses (`XAddrs`) whose host is the IP
address the answer came from are kept. Devices that advertise only other
hosts (or host names) are skipped, with a warning in the log. With
`--target` and no multicast, answers from other addresses than the targets
are ignored.

### Device and media services

`camtensor_ingest::onvif::Client` speaks SOAP 1.2 over HTTP:

| Operation | Service | Use |
|---|---|---|
| `GetSystemDateAndTime` | device (unauthenticated) | Camera clock offset, applied to WS-Security timestamps (cameras often run hours off). |
| `GetServices` (fallback `GetCapabilities`) | device | Media1 / Media2 service addresses. Addresses naming another host than the one you connected to (NAT, internal IPs) are mapped back to it. |
| `GetDeviceInformation` | device | Manufacturer, model, firmware, serial, hardware ID. |
| `GetProfiles`, `GetStreamUri` | Media2 if available (`ver20/media`), else Media1 (`ver10/media`, `RTP-Unicast` / `RTSP`) | Profiles (token, name, codec, resolution, frame rate) and their RTSP URIs. Media1 is used if Media2 fails. |

Authentication: every request carries a WS-Security `UsernameToken` with
`PasswordDigest` (`Base64(SHA-1(nonce + created + password))`), stamped with
the camera's clock. If the camera answers `401 Unauthorized` the client
switches to HTTP Digest (MD5, MD5-sess, SHA-256; `qop=auth`) or Basic, as the
challenge asks, and authorises later requests pre-emptively. A camera that
requires both gets both. A `NotAuthorized` fault is reported as an
authentication error ("check the user name, password and the camera's
clock").

HTTP Basic sends the password in clear text, and ONVIF runs over plain
`http://`, so a camera that only accepts Basic fails with an error unless
you opt in: `--allow-basic-over-http` (CLI discovery),
`allow_basic_over_http=True` (Python `discover_onvif`),
`DiscoverOptions::allow_basic_over_http` / `ClientOptions` (Rust), or
`&allow_basic_over_http=1` in an `onvif://` URL. Only do this on a network
you trust.

### `onvif://` streams

```yaml
streams:
  - id: door
    url: onvif://admin:secret@192.168.1.64/?profile=Profile_2   # token
    outputs: [detector]
  - id: yard
    url: onvif://192.168.1.65:8000/?profile=0                   # index (0-based)
    username: admin
    password: secret
    outputs: [detector]
```

* `profile`: a profile token, or else an index into the profile list.
  Default: the first profile with a video encoder (usually the main
  stream).
* The URI is resolved on every connect and reconnect, so cameras that change
  their URIs (or ports) after a reboot keep working.
* When the URI from the camera has no credentials and names the same host
  as the `onvif://` URL, the ONVIF credentials (and the stream's
  `username`/`password`) are used for RTSP. A URI on another host gets no
  credentials (a warning is logged); put them in an `rtsp://` URL yourself
  if that host is meant to have them.
* A URI may be `rtsps://`; the stream's `tls` options then apply.

### Limitations

* Only `http://` service addresses (ONVIF over HTTPS is rare on cameras).
* IPv4 multicast discovery only; IPv6 service addresses work when given
  directly.
* No PTZ, events or imaging services.

## RTSPS (RTSP over TLS)

```yaml
streams:
  - id: lobby
    url: rtsps://viewer:secret@10.0.0.30:322/stream1
    outputs: [detector]
    tls:
      fingerprint: "C2:A1:C2:71:...:E1:33"   # pin the camera's certificate (SHA-256)
      # ca: /etc/camtensor/cameras-ca.pem    # or trust a private CA
      # verify: false                        # INSECURE: accept any certificate
```

| Option | Default | Meaning |
|---|---|---|
| `verify` | `true` | Verify the certificate chain and host name (IP SAN for IP addresses) against `ca`, or the Mozilla root store (webpki-roots). |
| `ca` | none | PEM file with the trusted CA certificate(s); replaces the default roots. |
| `fingerprint` | none | SHA-256 of the camera's DER certificate (hex, `:` separators optional, `openssl x509 -noout -fingerprint -sha256 -in cam.crt` output accepted). Only that certificate is accepted; chain, expiry and host name are not checked. Takes precedence over `verify`/`ca`. |

Cameras almost always present self-signed certificates. Pin them with
`fingerprint` after checking the value out of band (camera web UI, or
`openssl s_client -connect cam:322 | openssl x509 -noout -fingerprint -sha256`
on a trusted network). When verification fails, the stream's `last_error`
names the certificate's fingerprint. `verify: false` is **insecure**: anyone
on the network path can impersonate the camera, read the video and capture
the credentials. Use it only for tests.

Python: `eng.add_stream(..., tls={"fingerprint": "..."})`. REST and C take
the same `tls` object in the stream JSON.

### How it works

retina, the RTSP client, connects with a plain `TcpStream` and has no hook
for TLS. Each RTSPS session therefore runs through a private proxy:

1. The source opens a listener on `127.0.0.1:<ephemeral>` and gives retina
   `rtsp://127.0.0.1:<port>/<random token>/<path>` with TCP interleaved
   transport.
2. The proxy accepts only connections whose first request carries the token,
   then opens a rustls (ring) connection to the camera.
3. RTSP messages are parsed on the way; interleaved `$` frames pass through
   untouched. Request URIs are rewritten to `rtsps://host:port/<path>`, and
   absolute URLs in responses (`Content-Base`, `Content-Location`,
   `Location`, `RTP-Info`, SDP `a=control`) are rewritten back, so retina's
   URL joining and `RTP-Info` matching work unchanged.
4. Authentication happens in the proxy. A Digest response hashes the request
   URI, which retina would compute over the loopback URL while the camera
   sees the rewritten one; the proxy instead answers `401` challenges itself
   (Digest MD5/SHA-256 or Basic) with the URI it actually sends, re-sends the
   request, and authorises later requests pre-emptively. retina never sees
   the credentials.
5. Every reconnect builds a new proxy, token and TLS session.

Caveats:

* TCP interleaved only (RTSPS with UDP would need SRTP, which retina does
  not implement); `transport: udp` is ignored for `rtsps://`.
* Client certificates (mutual TLS) are not supported.
* Every byte is copied once more through the loopback proxy, which is small
  next to decoding (a 1080p25 stream is about 1 MB/s).
