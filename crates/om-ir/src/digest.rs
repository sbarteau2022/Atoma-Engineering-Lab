//! The 32-byte digest every One Mind record is named by.
//!
//! Engine and harness records both name things by a [`Digest32`]; it lives
//! here so a crate that needs only the digest does not depend on the harness
//! types (`om_harness::ir`). Moved from `om_ir::harness` unchanged: the bytes
//! and their hex rendering are what they were.
//!
//! Provenance: ours; split out of `om_ir::harness` (packet P5-04), unchanged.

use std::fmt;

/// A 32-byte digest. This type only carries the bytes; `om-harness` computes
/// them (SHA-256).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest32(pub [u8; 32]);

impl Digest32 {
    /// All zero bytes. In a receipt it means "no previous receipt" (as `prev`)
    /// and "no executor ran" (as the executor identity).
    pub const ZERO: Digest32 = Digest32([0; 32]);
}

/// Lowercase hex, two characters a byte: the shared hex printer.
/// A [`Digest32`] prints itself the same way.
pub fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[usize::from(b >> 4)] as char);
        s.push(HEX[usize::from(b & 15)] as char);
    }
    s
}

impl fmt::Display for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest32({self})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_is_the_format_macros_rendering_of_every_byte() {
        let all: Vec<u8> = (0..=255).collect();
        let by_format: String = all.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex(&all), by_format);
        assert_eq!(hex(&[]), "");
        let d = Digest32(std::array::from_fn(|i| (i * 9) as u8));
        assert_eq!(hex(&d.0), d.to_string());
    }
}
