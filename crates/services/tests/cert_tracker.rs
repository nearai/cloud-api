use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use services::attestation::{compute_spki_hash, TlsCertTracker};
use uuid::Uuid;

const CERT_A: &[u8] = include_bytes!("../src/attestation/fixtures/tls_cert_a.pem");
const CERT_B: &[u8] = include_bytes!("../src/attestation/fixtures/tls_cert_b.pem");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> std::io::Result<Self> {
        let path = std::env::temp_dir().join(format!("cloud-api-cert-tracker-{}", Uuid::new_v4()));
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

#[test]
fn tracks_certificate_changes_from_real_files() -> Result<(), Box<dyn std::error::Error>> {
    let temp = TempDir::new()?;
    let cert_a_path = temp.path.join("cert-a.pem");
    write_cert_at(&cert_a_path, CERT_A, SystemTime::UNIX_EPOCH)?;
    let hash_a = compute_spki_hash(cert_a_path.to_str().ok_or("temporary path is not UTF-8")?)?;
    let cert_b_path = temp.path.join("cert-b.pem");
    write_cert_at(&cert_b_path, CERT_B, SystemTime::UNIX_EPOCH)?;
    let hash_b = compute_spki_hash(cert_b_path.to_str().ok_or("temporary path is not UTF-8")?)?;
    assert_ne!(hash_a, hash_b);

    let path = temp.path.join("tls-cert.pem");
    let initial_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    write_cert_at(&path, CERT_A, initial_time)?;
    let tracker = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));

    assert_eq!(tracker.current().as_deref(), Some(hash_a.as_str()));
    for _ in 0..5 {
        assert!(tracker.refresh_if_changed().is_none());
    }

    write_cert_at(&path, CERT_B, initial_time)?;
    assert!(tracker.refresh_if_changed().is_none());
    assert_eq!(tracker.current().as_deref(), Some(hash_a.as_str()));

    write_cert_at(&path, CERT_B, initial_time + Duration::from_secs(1))?;
    assert_eq!(
        tracker.refresh_if_changed().as_deref(),
        Some(hash_b.as_str())
    );
    assert_eq!(tracker.current().as_deref(), Some(hash_b.as_str()));

    write_cert_at(&path, CERT_B, initial_time + Duration::from_secs(2))?;
    assert!(tracker.refresh_if_changed().is_none());
    assert_eq!(tracker.current().as_deref(), Some(hash_b.as_str()));

    fs::remove_file(&path)?;
    assert!(tracker.refresh_if_changed().is_none());
    assert_eq!(tracker.current().as_deref(), Some(hash_b.as_str()));

    let late = TlsCertTracker::new(Some(path.to_string_lossy().into_owned()));
    assert!(late.current().is_none());
    assert!(late.refresh_if_changed().is_none());

    write_cert_at(&path, CERT_A, initial_time)?;
    assert_eq!(late.refresh_if_changed().as_deref(), Some(hash_a.as_str()));

    let inert = TlsCertTracker::new(None);
    assert!(inert.current().is_none());
    assert!(inert.refresh_if_changed().is_none());
    Ok(())
}
