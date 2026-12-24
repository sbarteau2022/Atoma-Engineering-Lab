//! SHA-256 of large buffers on the CPU's SHA instructions.
//!
//! The forward log digests every recurrent-state snapshot, tens of megabytes
//! a decode step on a hybrid model. The `sha2` crate uses the arm64
//! instructions only with its `asm` feature, which brings another crate; the
//! portable code it falls back to took 81% of the driver thread's time on the
//! M1 (packet S-2, ONE_MIND.md §8.4.7). macOS ships the same function on the
//! same instructions in the library every process already links.
//!
//! Provenance: written in this repository (2026-12-15, packet S-2).

/// SHA-256 of the concatenation of `parts`, or `None` where no system
/// implementation is bound and the caller uses its own.
pub fn sha256_parts(parts: &[&[u8]]) -> Option<[u8; 32]> {
    #[cfg(target_os = "macos")]
    return Some(common_crypto::sha256_parts(parts));
    #[cfg(not(target_os = "macos"))]
    {
        let _ = parts;
        None
    }
}

#[cfg(target_os = "macos")]
mod common_crypto {
    #![allow(unsafe_code)]

    use std::ffi::{c_int, c_void};

    /// `CC_SHA256_CTX` of `<CommonCrypto/CommonDigest.h>` is 26 32-bit words.
    /// This is larger and at least as aligned, and only the library reads it.
    #[repr(C, align(16))]
    struct Context([u32; 64]);

    extern "C" {
        fn CC_SHA256_Init(c: *mut Context) -> c_int;
        fn CC_SHA256_Update(c: *mut Context, data: *const c_void, len: u32) -> c_int;
        fn CC_SHA256_Final(md: *mut u8, c: *mut Context) -> c_int;
    }

    pub fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
        let mut c = Context([0; 64]);
        let mut out = [0u8; 32];
        // SAFETY: the context is larger than the library's and outlives the
        // calls; each chunk is a live slice no longer than `u32::MAX`; `out`
        // holds the 32 bytes of the digest.
        let ok = unsafe {
            let mut ok = CC_SHA256_Init(&mut c) == 1;
            for part in parts {
                for chunk in part.chunks(1 << 30) {
                    ok &= CC_SHA256_Update(&mut c, chunk.as_ptr().cast(), chunk.len() as u32) == 1;
                }
            }
            ok & (CC_SHA256_Final(out.as_mut_ptr(), &mut c) == 1)
        };
        // The header documents these calls as always returning 1.
        assert!(ok, "CommonCrypto SHA-256 reported a failure");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FIPS 180-4's examples, whole and split, wherever a function is bound.
    #[test]
    fn the_published_vectors() {
        let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let long = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
        let cases: [(&[&[u8]], &str); 5] = [
            (&[], empty),
            (&[b""], empty),
            (&[b"abc"], abc),
            (&[b"a", b"", b"bc"], abc),
            (
                &[b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"],
                long,
            ),
        ];
        for (parts, want) in cases {
            let got = sha256_parts(parts);
            assert_eq!(got.is_some(), cfg!(target_os = "macos"));
            if let Some(d) = got {
                let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
                assert_eq!(hex, want);
            }
        }
    }
}
