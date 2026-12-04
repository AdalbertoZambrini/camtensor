# Security policy

## Supported versions

Security fixes go to the latest released minor version.

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through GitHub's
[security advisories](https://github.com/AdalbertoZambrini/camtensor/security/advisories/new)
("Report a vulnerability"). Include the version, the platform and, if
possible, a minimal reproduction.

You will get an acknowledgement within a few days. A fix and an advisory are
published once a patched release is available.

## Scope notes

- camtensor connects to RTSP servers and parses untrusted bitstreams; parser
  crashes or memory-safety problems in those paths are in scope.
- The service (`camtensor serve`) binds to `127.0.0.1` by default. With a
  token (`--token-file` / `CAMTENSOR_TOKEN`) every REST request, metadata
  WebSocket and data-plane session must present it; without one, binding a
  non-loopback address is refused unless `--insecure` is passed. The REST
  API can use HTTPS and mutual TLS (`--tls-cert`, `--tls-key`,
  `--tls-client-ca`). The data plane is plain TCP: keep it on loopback or a
  trusted network. See [docs/service.md](docs/service.md).
- Credentials in stream URLs are redacted from REST responses, errors and
  logs; report any place where they leak.
