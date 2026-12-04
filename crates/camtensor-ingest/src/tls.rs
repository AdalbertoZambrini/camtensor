//! TLS client configuration for RTSPS: WebPKI verification (Mozilla roots
//! or a private CA), certificate pinning by SHA-256 fingerprint, or no
//! verification (insecure).

use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};
use sha2::{Digest as _, Sha256};

use camtensor_core::TlsConfig;

fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Accepts the peer certificate if its SHA-256 matches (`pin`), or any
/// certificate (`pin == None`, insecure). Handshake signatures are always
/// verified, so the peer must hold the certificate's private key.
#[derive(Debug)]
struct PinVerifier {
    pin: Option<[u8; 32]>,
    algs: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        match self.pin {
            None => Ok(ServerCertVerified::assertion()),
            Some(pin) => {
                let got: [u8; 32] = Sha256::digest(end_entity.as_ref()).into();
                if got == pin {
                    Ok(ServerCertVerified::assertion())
                } else {
                    Err(rustls::Error::General(format!(
                        "certificate fingerprint mismatch: server sent sha256 {}",
                        fingerprint_hex(&got)
                    )))
                }
            }
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algs)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algs)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

/// WebPKI verification that names the rejected certificate's fingerprint
/// (so that a self-signed camera certificate can be pinned after checking
/// it out of band).
#[derive(Debug)]
struct WebPki(Arc<rustls::client::WebPkiServerVerifier>);

impl ServerCertVerifier for WebPki {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        self.0
            .verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
            .map_err(|e| {
                let fp: [u8; 32] = Sha256::digest(end_entity.as_ref()).into();
                rustls::Error::General(format!(
                    "{e}; server certificate sha256 {} (set tls.ca, or tls.fingerprint after checking it)",
                    fingerprint_hex(&fp)
                ))
            })
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_verify_schemes()
    }
}

/// `AB:CD:...` (as printed by `openssl x509 -fingerprint -sha256`).
pub(crate) fn fingerprint_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02X}")).collect::<Vec<_>>().join(":")
}

/// Builds the rustls client configuration for `opts`.
pub(crate) fn client_config(opts: &TlsConfig) -> Result<Arc<ClientConfig>, String> {
    let provider = provider();
    let builder = ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("tls: {e}"))?;
    let pin = opts.fingerprint_bytes().map_err(|e| e.to_string())?;
    let cfg = if pin.is_some() || !opts.verify {
        let v = PinVerifier { pin, algs: provider.signature_verification_algorithms };
        builder.dangerous().with_custom_certificate_verifier(Arc::new(v)).with_no_client_auth()
    } else {
        let mut roots = RootCertStore::empty();
        match &opts.ca {
            Some(path) => {
                let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(path)
                    .map_err(|e| format!("tls.ca {path}: {e}"))?
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("tls.ca {path}: {e}"))?;
                let (added, _) = roots.add_parsable_certificates(certs);
                if added == 0 {
                    return Err(format!("tls.ca {path}: no usable certificate"));
                }
            }
            None => roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned()),
        }
        let webpki =
            rustls::client::WebPkiServerVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|e| format!("tls: {e}"))?;
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(WebPki(webpki)))
            .with_no_client_auth()
    };
    Ok(Arc::new(cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configs() {
        assert!(client_config(&TlsConfig::default()).is_ok());
        assert!(client_config(&TlsConfig { verify: false, ..Default::default() }).is_ok());
        let pinned = TlsConfig { fingerprint: Some("ab".repeat(32)), ..Default::default() };
        assert!(client_config(&pinned).is_ok());
        let bad = TlsConfig { fingerprint: Some("xyz".into()), ..Default::default() };
        assert!(client_config(&bad).is_err());
        let missing = TlsConfig { ca: Some("/nonexistent/ca.pem".into()), ..Default::default() };
        assert!(client_config(&missing).unwrap_err().contains("tls.ca"));
        assert_eq!(fingerprint_hex(&[0xab, 0x01]), "AB:01");
    }
}
