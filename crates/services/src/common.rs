pub const API_KEY_PREFIX: &str = "sk-";
pub const API_KEY_LENGTH: usize = 35;

/// Maximum serialized size for metadata blobs (e.g. conversation metadata, response metadata)
pub const MAX_METADATA_SIZE_BYTES: usize = 16 * 1024;

/// Encryption header keys used in params.extra for passing encryption information
/// These keys are used to pass encryption headers from API routes to completion services.
/// Note: These use underscores (x_signing_algo) for params.extra HashMap keys,
/// while HTTP headers use hyphens (x-signing-algo).
pub mod encryption_headers {
    /// Key for signing algorithm in params.extra (corresponds to x-signing-algo HTTP header)
    pub const SIGNING_ALGO: &str = "x_signing_algo";
    /// Key for client public key in params.extra (corresponds to x-client-pub-key HTTP header)
    pub const CLIENT_PUB_KEY: &str = "x_client_pub_key";
    /// Key for model public key in params.extra (corresponds to x-model-pub-key HTTP header)
    pub const MODEL_PUB_KEY: &str = "x_model_pub_key";
    /// Key for encryption version in params.extra (corresponds to x-encryption-version HTTP header)
    pub const ENCRYPTION_VERSION: &str = "x_encryption_version";
    pub const KEY_MODE: &str = "x_key_mode";
    /// Key for full field encryption opt-in (corresponds to x-encrypt-all-fields HTTP header)
    pub const ENCRYPT_ALL_FIELDS: &str = "x_encrypt_all_fields";
}

pub(crate) fn lower_hex(value: &str, bytes: usize) -> bool {
    value.len() == 2 * bytes
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn is_valid_api_key_format(key: &str) -> bool {
    key.starts_with(API_KEY_PREFIX) && key.len() == API_KEY_LENGTH
}

/// Value admin reads return in place of a stored `providerConfig.api_key`.
pub const REDACTED_API_KEY: &str = "***";
