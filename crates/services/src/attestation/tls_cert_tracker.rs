use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, RwLock,
    },
    time::SystemTime,
};

use super::environment::spki_hash_from_pem;

/// The certificate PEM and the SPKI fingerprint computed from those exact bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct TlsCertSnapshot {
    pub fingerprint: String,
    pub pem: String,
}

pub struct TlsCertTracker {
    cert_path: Option<String>,
    inner: RwLock<TlsCertTrackerState>,
    missing_warned: AtomicBool,
}

struct TlsCertTrackerState {
    snapshot: Option<Arc<TlsCertSnapshot>>,
    /// Mtime of the last file version read and hashed successfully.
    last_mtime: Option<SystemTime>,
    /// Mtime of the last failed read or hash, so a failure is retried on every
    /// refresh (the file may be half-written) but warned about once per mtime.
    warned_mtime: Option<SystemTime>,
}

impl TlsCertTracker {
    pub fn new(cert_path: Option<String>) -> Self {
        let tracker = Self {
            cert_path,
            inner: RwLock::new(TlsCertTrackerState {
                snapshot: None,
                last_mtime: None,
                warned_mtime: None,
            }),
            missing_warned: AtomicBool::new(false),
        };
        tracker.refresh_if_changed();
        tracker
    }

    /// The last good certificate, if any. Take one snapshot per request and use
    /// it for everything derived from the certificate.
    pub fn snapshot(&self) -> Option<Arc<TlsCertSnapshot>> {
        self.inner
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .snapshot
            .clone()
    }

    /// Re-reads the file when its mtime changed. Returns the new fingerprint
    /// when it differs from the previous one.
    pub fn refresh_if_changed(&self) -> Option<String> {
        let path = self.cert_path.as_deref()?;
        let observed_mtime = self.stat_mtime(path)?;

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
        let latest_mtime = self.stat_mtime(path)?;
        if state.last_mtime == Some(latest_mtime) {
            return None;
        }

        let loaded = std::fs::read_to_string(path)
            .map_err(|error| error.to_string())
            .and_then(|pem| spki_hash_from_pem(pem.as_bytes()).map(|hash| (pem, hash)));
        let (pem, fingerprint) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                if state.warned_mtime != Some(latest_mtime) {
                    state.warned_mtime = Some(latest_mtime);
                    tracing::warn!(
                        tls_cert_path = %path,
                        error = %error,
                        "Failed to load TLS cert, keeping cached certificate"
                    );
                }
                return None;
            }
        };
        state.last_mtime = Some(latest_mtime);
        state.warned_mtime = None;
        let changed = state
            .snapshot
            .as_ref()
            .map(|snapshot| snapshot.fingerprint.as_str())
            != Some(fingerprint.as_str());
        state.snapshot = Some(Arc::new(TlsCertSnapshot {
            fingerprint: fingerprint.clone(),
            pem,
        }));
        changed.then_some(fingerprint)
    }

    /// The file's mtime; warns once per disappearance, not on every request.
    fn stat_mtime(&self, path: &str) -> Option<SystemTime> {
        match std::fs::metadata(path).and_then(|metadata| metadata.modified()) {
            Ok(mtime) => {
                self.missing_warned.store(false, Ordering::Relaxed);
                Some(mtime)
            }
            Err(error) => {
                if !self.missing_warned.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        tls_cert_path = %path,
                        error = %error,
                        "Failed to stat TLS cert file, keeping cached certificate"
                    );
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::{self, File},
        io::Write,
        path::{Path, PathBuf},
        time::Duration,
    };

    use uuid::Uuid;

    use super::*;
    use crate::attestation::compute_spki_hash;

    const CERT_A: &[u8] = include_bytes!("fixtures/tls_cert_a.pem");
    const CERT_B: &[u8] = include_bytes!("fixtures/tls_cert_b.pem");

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> std::io::Result<Self> {
            let path =
                std::env::temp_dir().join(format!("cloud-api-cert-tracker-{}", Uuid::new_v4()));
            fs::create_dir(&path)?;
            Ok(Self { path })
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_cert_at(path: &Path, contents: &[u8], modified: SystemTime) -> std::io::Result<()> {
        let mut file = File::create(path)?;
        file.write_all(contents)?;
        file.set_modified(modified)
    }

    fn fingerprint_of(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
        Ok(compute_spki_hash(
            path.to_str().ok_or("temporary path is not UTF-8")?,
        )?)
    }

    fn fingerprint(tracker: &TlsCertTracker) -> Option<String> {
        tracker
            .snapshot()
            .map(|snapshot| snapshot.fingerprint.clone())
    }

    #[test]
    fn tracks_certificate_changes_from_real_files() -> Result<(), Box<dyn std::error::Error>> {
        let temp = TempDir::new()?;
        let cert_a_path = temp.path.join("cert-a.pem");
        write_cert_at(&cert_a_path, CERT_A, SystemTime::UNIX_EPOCH)?;
        let hash_a = fingerprint_of(&cert_a_path)?;
        let cert_b_path = temp.path.join("cert-b.pem");
        write_cert_at(&cert_b_path, CERT_B, SystemTime::UNIX_EPOCH)?;
        let hash_b = fingerprint_of(&cert_b_path)?;
        assert_ne!(hash_a, hash_b);

        let path = temp.path.join("tls-cert.pem");
        let initial_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        write_cert_at(&path, CERT_A, initial_time)?;
        let tracker = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));

        assert_eq!(fingerprint(&tracker).as_deref(), Some(hash_a.as_str()));
        for _ in 0..5 {
            assert!(tracker.refresh_if_changed().is_none());
        }

        write_cert_at(&path, CERT_B, initial_time)?;
        assert!(tracker.refresh_if_changed().is_none());
        assert_eq!(fingerprint(&tracker).as_deref(), Some(hash_a.as_str()));

        write_cert_at(&path, CERT_B, initial_time + Duration::from_secs(1))?;
        assert_eq!(
            tracker.refresh_if_changed().as_deref(),
            Some(hash_b.as_str())
        );
        assert_eq!(fingerprint(&tracker).as_deref(), Some(hash_b.as_str()));

        write_cert_at(&path, CERT_B, initial_time + Duration::from_secs(2))?;
        assert!(tracker.refresh_if_changed().is_none());
        assert_eq!(fingerprint(&tracker).as_deref(), Some(hash_b.as_str()));

        fs::remove_file(&path)?;
        assert!(tracker.refresh_if_changed().is_none());
        assert_eq!(fingerprint(&tracker).as_deref(), Some(hash_b.as_str()));

        let late = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));
        assert!(late.snapshot().is_none());
        assert!(late.refresh_if_changed().is_none());

        write_cert_at(&path, CERT_A, initial_time)?;
        assert_eq!(late.refresh_if_changed().as_deref(), Some(hash_a.as_str()));

        let inert = TlsCertTracker::new(None);
        assert!(inert.snapshot().is_none());
        assert!(inert.refresh_if_changed().is_none());
        Ok(())
    }

    #[test]
    fn failed_load_keeps_last_good_snapshot_and_retries_at_same_mtime(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let temp = TempDir::new()?;
        let path = temp.path.join("tls-cert.pem");
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        write_cert_at(&path, CERT_A, t0)?;
        let tracker = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));
        let good = tracker.snapshot().ok_or("missing initial snapshot")?;

        let m = t0 + Duration::from_secs(1);
        write_cert_at(&path, b"not a certificate", m)?;
        for _ in 0..3 {
            assert!(tracker.refresh_if_changed().is_none());
            assert_eq!(tracker.snapshot().as_deref(), Some(&*good));
        }

        // A half-written copy completing at the same mtime is picked up.
        write_cert_at(&path, CERT_B, m)?;
        let hash_b = tracker
            .refresh_if_changed()
            .ok_or("completed file not seen")?;
        let snapshot = tracker.snapshot().ok_or("missing snapshot")?;
        assert_eq!(snapshot.fingerprint, hash_b);
        assert_eq!(snapshot.pem.as_bytes(), CERT_B);
        assert_ne!(snapshot.fingerprint, good.fingerprint);
        Ok(())
    }

    #[test]
    fn snapshot_pem_and_fingerprint_always_match() -> Result<(), Box<dyn std::error::Error>> {
        let temp = TempDir::new()?;
        let path = temp.path.join("tls-cert.pem");
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        write_cert_at(&path, CERT_A, t0)?;
        let tracker = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));

        for (i, cert) in [CERT_B, CERT_A, CERT_B].into_iter().enumerate() {
            let snapshot = tracker.snapshot().ok_or("missing snapshot")?;
            assert_eq!(
                spki_hash_from_pem(snapshot.pem.as_bytes())?,
                snapshot.fingerprint
            );
            write_cert_at(&path, cert, t0 + Duration::from_secs(i as u64 + 1))?;
            tracker.refresh_if_changed();
        }
        let snapshot = tracker.snapshot().ok_or("missing snapshot")?;
        assert_eq!(snapshot.pem.as_bytes(), CERT_B);
        assert_eq!(
            spki_hash_from_pem(snapshot.pem.as_bytes())?,
            snapshot.fingerprint
        );
        Ok(())
    }
}
