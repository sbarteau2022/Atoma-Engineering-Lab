//! SHA-256 of many equal-length blocks at once, one block a vector lane.
//!
//! A processor without SHA instructions hashes one message at about 0.2 GB/s
//! (the Kaggle T4 host, 2026-12-23: 104 ms for one 20 MB state, 206 ms of a
//! 240 ms decode step for four). It still has wide vectors, and SHA-256 is
//! 32-bit additions, rotations and logic, so 8 (AVX2) or 16 (AVX-512) blocks
//! go through the same rounds side by side. This is not another hash: every
//! lane is FIPS 180-4's SHA-256 of its own block.
//!
//! The rounds are written over plain arrays and compiled once per vector
//! width; there are no intrinsics.
//!
//! Provenance: written in this repository (2026-12-23) from FIPS 180-4.

/// Lanes this processor hashes at once, or `None` where one message at a time
/// is the better way: it has SHA instructions, or no vectors this file knows.
pub fn lanes() -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha") {
            return None;
        }
        return widths().last().copied();
    }
    #[allow(unreachable_code)]
    None
}

/// Every lane count this processor can run, narrowest first.
pub fn widths() -> Vec<usize> {
    #[allow(unused_mut)]
    let mut w = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            w.push(8);
        }
        if x86::has_avx512() {
            w.push(16);
        }
    }
    w
}

/// The SHA-256 of each block, `lanes` at a time. `None` unless `lanes` is one
/// of [`widths`], `blocks` is a multiple of it, and all blocks have one
/// length that is a multiple of 64.
pub fn sha256_each(lanes: usize, blocks: &[&[u8]]) -> Option<Vec<[u8; 32]>> {
    let length = blocks.first().map_or(0, |b| b.len());
    if !widths().contains(&lanes)
        || !blocks.len().is_multiple_of(lanes)
        || !length.is_multiple_of(64)
        || blocks.iter().any(|b| b.len() != length)
    {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    return Some(x86::sha256_each(lanes, blocks));
    #[allow(unreachable_code)]
    None
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    #![allow(unsafe_code)]

    use std::array::from_fn;

    pub fn has_avx512() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }

    /// The caller has checked `lanes` against [`super::widths`].
    pub fn sha256_each(lanes: usize, blocks: &[&[u8]]) -> Vec<[u8; 32]> {
        let mut out = Vec::with_capacity(blocks.len());
        for group in blocks.chunks_exact(lanes) {
            // SAFETY: `widths` lists 8 only where AVX2 was detected and 16
            // only where AVX-512 F, BW and VL were.
            match lanes {
                8 => out.extend(unsafe { avx2(&from_fn(|i| group[i])) }),
                16 => out.extend(unsafe { avx512(&from_fn(|i| group[i])) }),
                _ => unreachable!("lanes={lanes} is not in widths()"),
            }
        }
        out
    }

    #[target_feature(enable = "avx2")]
    fn avx2(blocks: &[&[u8]; 8]) -> [[u8; 32]; 8] {
        hash(blocks)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn avx512(blocks: &[&[u8]; 16]) -> [[u8; 32]; 16] {
        hash(blocks)
    }

    /// One word of each lane.
    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Words<const N: usize>([u32; N]);

    /// `Words` whose lane `i` is `$e`.
    macro_rules! each {
        ($i:ident, $e:expr) => {{
            let mut r = [0u32; N];
            for $i in 0..N {
                r[$i] = $e;
            }
            Words(r)
        }};
    }

    #[inline(always)]
    fn hash<const N: usize>(blocks: &[&[u8]; N]) -> [[u8; 32]; N] {
        let mut state: [Words<N>; 8] = from_fn(|j| Words([H0[j]; N]));
        compress(&mut state, blocks);
        // The length is a multiple of 64, so the padding is a block alone.
        let mut pad = [0u8; 64];
        pad[0] = 0x80;
        pad[56..].copy_from_slice(&(blocks[0].len() as u64 * 8).to_be_bytes());
        compress(&mut state, &[&pad[..]; N]);
        from_fn(|i| {
            let mut out = [0u8; 32];
            for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(&state) {
                *bytes = word.0[i].to_be_bytes();
            }
            out
        })
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn compress<const N: usize>(state: &mut [Words<N>; 8], blocks: &[&[u8]; N]) {
        for at in (0..blocks[0].len()).step_by(64) {
            let mut w = [Words([0u32; N]); 64];
            for t in 0..16 {
                let o = at + t * 4;
                w[t] = each!(i, {
                    let b = &blocks[i][o..o + 4];
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                });
            }
            for t in 16..64 {
                let (w2, w7, w15, w16) = (w[t - 2], w[t - 7], w[t - 15], w[t - 16]);
                w[t] = each!(i, {
                    let (x, y) = (w15.0[i], w2.0[i]);
                    let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
                    let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
                    s1.wrapping_add(w7.0[i])
                        .wrapping_add(s0)
                        .wrapping_add(w16.0[i])
                });
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            for t in 0..64 {
                let t1 = each!(i, {
                    let x = e.0[i];
                    let s1 = x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25);
                    let ch = (x & f.0[i]) ^ (!x & g.0[i]);
                    h.0[i]
                        .wrapping_add(s1)
                        .wrapping_add(ch)
                        .wrapping_add(K[t])
                        .wrapping_add(w[t].0[i])
                });
                let t2 = each!(i, {
                    let x = a.0[i];
                    let s0 = x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22);
                    s0.wrapping_add((x & b.0[i]) ^ (x & c.0[i]) ^ (b.0[i] & c.0[i]))
                });
                h = g;
                g = f;
                f = e;
                e = each!(i, d.0[i].wrapping_add(t1.0[i]));
                d = c;
                c = b;
                b = a;
                a = each!(i, t1.0[i].wrapping_add(t2.0[i]));
            }
            for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *s = each!(i, s.0[i].wrapping_add(v.0[i]));
            }
        }
    }

    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(d: &[u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// 64 zero bytes in one lane and 64 bytes of `a` in the others, at every
    /// width; the answers are `sha256sum`'s.
    #[test]
    fn each_lane_is_the_hash_of_its_own_block() {
        let (zeros, letters) = ([0u8; 64], [b'a'; 64]);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert!(!widths().is_empty(), "nothing would be tested");
        }
        for n in widths() {
            for odd in 0..n {
                let mut blocks = vec![&letters[..]; n];
                blocks[odd] = &zeros;
                let digests = sha256_each(n, &blocks).unwrap();
                assert_eq!(digests.len(), n);
                for (i, d) in digests.iter().enumerate() {
                    let want = if i == odd {
                        "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b"
                    } else {
                        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
                    };
                    assert_eq!(hex(d), want, "{n} lanes, lane {i}");
                }
            }
        }
    }

    #[test]
    fn what_the_lanes_cannot_take_is_refused() {
        let block = [0u8; 128];
        assert!(sha256_each(3, &[&block[..]; 3]).is_none());
        for n in widths() {
            assert!(sha256_each(n, &vec![&block[..]; n - 1]).is_none());
            assert!(sha256_each(n, &vec![&block[..100]; n]).is_none());
            let mut mixed = vec![&block[..]; n];
            mixed[n - 1] = &block[..64];
            assert!(sha256_each(n, &mixed).is_none());
        }
    }
}
