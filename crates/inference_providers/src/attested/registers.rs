/// Size in bytes of a SHA-384 measurement register.
pub const REGISTER_LEN: usize = 48;

/// Require exactly one register encoded as hexadecimal without a prefix.
pub fn is_register_hex(s: &str) -> bool {
    s.len() == 2 * REGISTER_LEN && s.bytes().all(|b| b.is_ascii_hexdigit())
}
