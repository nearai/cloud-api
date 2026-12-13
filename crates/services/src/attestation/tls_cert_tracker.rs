use std::{sync::RwLock, time::SystemTime};

use super::{environment::load_tls_cert_fingerprint_from_path, AttestationService};

pub struct TlsCertTracker {
    cert_path: Option<String>,
    inner: RwLock<TlsCertTrackerState>,
}

struct TlsCertTrackerState {
    fingerprint: Option<String>,
    last_mtime: Option<SystemTime>,
}

impl TlsCertTracker {
    pub fn new(cert_path: Option<String>) -> Self {
        let state = match cert_path.as_deref() {
            Some(path) => {
                let fingerprint = load_tls_cert_fingerprint_from_path(path);
                let last_mtime = fingerprint.as_ref().and_then(|_| {
                    std::fs::metadata(path)
                        .and_then(|metadata| metadata.modified())
                        .map_err(|error| {
                            tracing::warn!(
                                tls_cert_path = %path,
                                error = %error,
                                "Failed to stat TLS cert file, keeping cached fingerprint"
                            );
                        })
                        .ok()
                });
                TlsCertTrackerState {
                    fingerprint,
                    last_mtime,
                }
            }
            None => TlsCertTrackerState {
                fingerprint: None,
                last_mtime: None,
            },
        };

        Self {
            cert_path,
            inner: RwLock::new(state),
        }
    }

    pub fn current(&self) -> Option<String> {
        self.inner
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .fingerprint
            .clone()
    }

    pub fn refresh_if_changed(&self) -> Option<String> {
        let path = self.cert_path.as_deref()?;
        let observed_mtime = match std::fs::metadata(path).and_then(|metadata| metadata.modified())
        {
            Ok(mtime) => mtime,
            Err(error) => {
                tracing::warn!(
                    tls_cert_path = %path,
                    error = %error,
                    "Failed to stat TLS cert file, keeping cached fingerprint"
                );
                return None;
            }
        };

        if self
            .inner
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .last_mtime
            == Some(observed_mtime)
        {
            return None;
        }

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|error| error.into_inner());
        let latest_mtime = match std::fs::metadata(path).and_then(|metadata| metadata.modified()) {
            Ok(mtime) => mtime,
            Err(error) => {
                tracing::warn!(
                    tls_cert_path = %path,
                    error = %error,
                    "Failed to stat TLS cert file, keeping cached fingerprint"
                );
                return None;
            }
        };
        if state.last_mtime == Some(latest_mtime) {
            return None;
        }

        let fingerprint = match super::compute_spki_hash(path) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                tracing::warn!(
                    tls_cert_path = %path,
                    error = %error,
                    "Failed to re-hash TLS cert after rotation, keeping cached fingerprint"
                );
                return None;
            }
        };
        let changed = state.fingerprint.as_deref() != Some(fingerprint.as_str());
        state.last_mtime = Some(latest_mtime);
        if changed {
            state.fingerprint = Some(fingerprint.clone());
            Some(fingerprint)
        } else {
            None
        }
    }
}

impl AttestationService {
    pub(in crate::attestation) fn refresh_tls_cert_fingerprint(&self) {
        if self.tls_cert_fingerprint.refresh_if_changed().is_some() {
            if let Some(cache) = &self.report_cache {
                cache.invalidate_all();
            }
        }
    }
}
