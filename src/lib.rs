//! z0-miner: QPoW miner for z0 pools (CPU, CUDA, wgpu).

pub mod miner;
pub mod proto;
pub mod tls;

use primitive_types::U512;

/// Nonce whose high half is `prefix` (the z0 commitment) and low half is `low`.
pub fn nonce_with_prefix(prefix: &[u8; 32], low: &[u8; 32]) -> U512 {
    let mut b = [0u8; 64];
    b[..32].copy_from_slice(prefix);
    b[32..].copy_from_slice(low);
    U512::from_big_endian(&b)
}
