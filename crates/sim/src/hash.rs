//! One number that stands for the whole state, to compare two runs.

use std::hash::{Hash, Hasher};

/// FNV-1a. Unlike the standard hasher, it gives the same result on every
/// machine and Rust version, whatever the byte order or pointer size.
struct StableHasher(u64);

impl Hasher for StableHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn write_u16(&mut self, value: u16) {
        self.write(&value.to_le_bytes());
    }

    fn write_u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    fn write_u128(&mut self, value: u128) {
        self.write(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_isize(&mut self, value: isize) {
        self.write_u64(value as i64 as u64);
    }

    // The signed versions of the fixed sizes call the unsigned ones above.

    fn finish(&self) -> u64 {
        self.0
    }
}

pub fn stable_hash(value: &impl Hash) -> u64 {
    let mut hasher = StableHasher(0xCBF2_9CE4_8422_2325);
    value.hash(&mut hasher);
    hasher.finish()
}

/// The first tick at which two runs differ, given one hash per tick from tick 1.
///
/// If one run is longer, the runs differ at the first tick the other lacks.
pub fn first_difference(a: &[u64], b: &[u64]) -> Option<u64> {
    let shared = a.iter().zip(b).position(|(a, b)| a != b);
    let index = shared.or((a.len() != b.len()).then(|| a.len().min(b.len())))?;
    Some(index as u64 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_value_never_changes() {
        // FNV-1a of the bytes "a", from the algorithm's published test values.
        let mut hasher = StableHasher(0xCBF2_9CE4_8422_2325);
        hasher.write(b"a");
        assert_eq!(hasher.finish(), 0xAF63_DC4C_8601_EC8C);
    }

    #[test]
    fn reports_the_first_different_tick() {
        assert_eq!(first_difference(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_difference(&[1, 2, 3], &[1, 9, 9]), Some(2));
        assert_eq!(first_difference(&[1, 2], &[1, 2, 3]), Some(3));
    }
}
