//! Packet MEM-3, predictions N1, N3 and N4 (evidence/memory-audit/
//! PREREG-MEM-3.txt): a code for K/V pages of bf16, beside the store and
//! wired to nothing.
//!
//! Provenance: written in this repository (2026-12-25, packet MEM-3). The
//! idea of coding exponents in groups is the measurement's of
//! scripts/bench/state_bytes.py; no outside code.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::time::Instant;

/// Tokens of one channel that share a base.
const GROUP: usize = 8;

/// Rows of bf16 numbers: `planes` runs of `tokens` rows of `width` channels.
#[derive(Clone, Copy)]
struct Shape {
    planes: usize,
    tokens: usize,
    width: usize,
}

/// The base whose window of `size` exponents holds the most of `counts`,
/// which has none outside `lo..=hi`.
fn window(counts: &[u8; 256], lo: u8, hi: u8, size: usize) -> u8 {
    let at = |e: usize| u32::from(counts[e]);
    let last = 256 - size;
    let from = usize::from(lo).min(last);
    let mut held = (from..from + size).map(at).sum::<u32>();
    let (mut most, mut best) = (held, from);
    for b in from..last.min(hi.into()) {
        held = held + at(b + size) - at(b);
        if held > most {
            (most, best) = (held, b + 1);
        }
    }
    best as u8
}

/// The number of groups that need 4 bits; a base for 3 and one for 4 bits of
/// each channel; a bit for each group that needs 4; sign and mantissa of each
/// number; the 3 low bits of each exponent over its base, eight tokens of a
/// channel in 3 bytes that lie a row apart; the fourth bits, a byte for each
/// group that has them; the groups 4 bits do not hold, by index, as they are.
///
/// The rows lie so that the reader does the same thing to each channel of a
/// row, which a compiler turns into vector code.
fn encode(raw: &[u8], s: Shape) -> Vec<u8> {
    let (w, numbers) = (s.width, s.planes * s.width * s.tokens);
    assert_eq!(raw.len(), 2 * numbers);
    let raw = raw.as_chunks::<2>().0;
    let rest: Vec<u8> = raw.iter().map(|v| (v[1] & 0x80) | (v[0] & 0x7F)).collect();
    let e: Vec<u8> = raw.iter().map(|v| (v[1] << 1) | (v[0] >> 7)).collect();
    let (mut b3, mut b4) = (Vec::new(), Vec::new());
    let mut counts = [0_u8; 256];
    for plane in e.chunks_exact(s.tokens * w) {
        for c in 0..w {
            let (mut lo, mut hi) = (255, 0);
            for t in 0..s.tokens {
                let x = plane[t * w + c];
                counts[usize::from(x)] += 1;
                (lo, hi) = (lo.min(x), hi.max(x));
            }
            b3.push(window(&counts, lo, hi, 8));
            b4.push(window(&counts, lo, hi, 16));
            counts[lo.into()..=hi.into()].fill(0);
        }
    }
    let mut four = vec![0_u8; numbers / GROUP / 8];
    let (mut low, mut high, mut odd) = (Vec::new(), Vec::new(), Vec::new());
    for (row, e) in e.chunks_exact(GROUP * w).enumerate() {
        let channel = row / (s.tokens / GROUP) * w;
        let mut base = b3[channel..][..w].to_vec();
        for c in 0..w {
            let group: [u8; 8] = std::array::from_fn(|t| e[t * w + c]);
            let over = |b: u8| group.map(|x| x.wrapping_sub(b));
            if over(base[c]).iter().all(|&d| d < 8) {
                continue;
            }
            let at = row * w + c;
            four[at / 8] |= 1 << (at % 8);
            base[c] = b4[channel + c];
            let d = over(base[c]);
            high.push((0..8).fold(0, |bits, t| bits | (((d[t] >> 3) & 1) << t)));
            if d.iter().any(|&d| d > 15) {
                odd.extend((at as u32).to_le_bytes());
                odd.extend(group);
            }
        }
        let d = |t: usize, c: usize| e[t * w + c].wrapping_sub(base[c]) & 7;
        low.extend((0..w).map(|c| d(0, c) | (d(1, c) << 3) | (d(2, c) << 6)));
        low.extend(
            (0..w).map(|c| (d(2, c) >> 2) | (d(3, c) << 1) | (d(4, c) << 4) | (d(5, c) << 7)),
        );
        low.extend((0..w).map(|c| (d(5, c) >> 1) | (d(6, c) << 2) | (d(7, c) << 5)));
    }
    let many = (high.len() as u32).to_le_bytes().to_vec();
    [many, b3, b4, four, rest, low, high, odd].concat()
}

/// Token `T` of a row of groups: its 3 low bits begin at bit `DOWN` of the
/// first row of bytes and end in the second, moved up by `UP` (8: not there).
fn line<const T: u32, const DOWN: u32, const UP: u32>(
    (rest, out): (&[u8], &mut [[u8; 2]]),
    [first, second]: [&[u8]; 2],
    (base, high): (&[u8], &[u8]),
) {
    let w = out.len();
    let (rest, first, second) = (&rest[..w], &first[..w], &second[..w]);
    let (base, high) = (&base[..w], &high[..w]);
    for c in 0..w {
        let low = ((first[c] >> DOWN) | second[c].checked_shl(UP).unwrap_or(0)) & 7;
        let e = (low | (((high[c] >> T) & 1) << 3)).wrapping_add(base[c]);
        let (sign, mantissa) = (rest[c] & 0x80, rest[c] & 0x7F);
        out[c] = ((u16::from(sign) << 8) | (u16::from(e) << 7) | u16::from(mantissa)).to_le_bytes();
    }
}

/// `None` for bytes that are not a page of this shape. The digest is checked
/// before; this keeps a wrong length from being read past.
fn decode(coded: &[u8], s: Shape, out: &mut Vec<u8>) -> Option<()> {
    let (w, channels) = (s.width, s.planes * s.width);
    let (numbers, groups) = (channels * s.tokens, channels * s.tokens / GROUP);
    let (many, left) = coded.split_first_chunk::<4>()?;
    let (b3, left) = left.split_at_checked(channels)?;
    let (b4, left) = left.split_at_checked(channels)?;
    let (four, left) = left.split_at_checked(groups / 8)?;
    let (rest, left) = left.split_at_checked(numbers)?;
    let (low, left) = left.split_at_checked(3 * groups)?;
    let (highs, odd) = left.split_at_checked(u32::from_le_bytes(*many) as usize)?;
    let (odd, []) = odd.as_chunks::<12>() else {
        return None;
    };
    let mut highs = highs.iter();
    out.clear();
    out.resize(2 * numbers, 0);
    let out = out.as_chunks_mut::<2>().0;
    let (mut base, mut high) = (vec![0; w], vec![0; w]);
    for row in 0..groups / w {
        let channel = row / (s.tokens / GROUP) * w;
        base.copy_from_slice(&b3[channel..][..w]);
        high.fill(0);
        for (i, &bits) in four[row * w / 8..][..w / 8].iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let c = 8 * i + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                base[c] = b4[channel + c];
                high[c] = *highs.next()?;
            }
        }
        let (l0, l) = low[3 * row * w..][..3 * w].split_at(w);
        let (l1, l2) = l.split_at(w);
        let rest = &rest[row * GROUP * w..][..GROUP * w];
        let out = &mut out[row * GROUP * w..][..GROUP * w];
        let (base, high) = (&base[..w], &high[..w]);
        let mut lines = rest.chunks_exact(w).zip(out.chunks_exact_mut(w));
        let of = (&base[..], &high[..]);
        line::<0, 0, 8>(lines.next()?, [l0, l0], of);
        line::<1, 3, 8>(lines.next()?, [l0, l0], of);
        line::<2, 6, 2>(lines.next()?, [l0, l1], of);
        line::<3, 1, 8>(lines.next()?, [l1, l1], of);
        line::<4, 4, 8>(lines.next()?, [l1, l1], of);
        line::<5, 7, 1>(lines.next()?, [l1, l2], of);
        line::<6, 2, 8>(lines.next()?, [l2, l2], of);
        line::<7, 5, 8>(lines.next()?, [l2, l2], of);
    }
    for group in odd {
        let at = u32::from_le_bytes(*group.first_chunk()?) as usize;
        for (t, &e) in group[4..].iter().enumerate() {
            let v = out.get_mut((at / w * GROUP + t) * w + at % w)?;
            *v = [(v[0] & 0x7F) | (e << 7), (v[1] & 0x80) | (e >> 1)];
        }
    }
    highs.next().is_none().then_some(())
}

#[test]
fn every_page_comes_back_byte_for_byte() {
    let s = Shape {
        planes: 2,
        tokens: 16,
        width: 16,
    };
    let mut x = 1_u64;
    for spread in [0, 3, 7, 15, 40, 255] {
        let raw: Vec<u8> = (0..s.planes * s.tokens * s.width)
            .flat_map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let e = 255 - (x >> 40) as u16 % (spread + 1);
                ((e << 7) | (x >> 20) as u16 & 0x807F).to_le_bytes()
            })
            .collect();
        let coded = encode(&raw, s);
        let mut back = Vec::new();
        decode(&coded, s, &mut back).unwrap();
        assert_eq!(back, raw, "{spread}");
        for cut in 0..coded.len() {
            // Whole groups cut from the end are the digest's to notice.
            let whole = decode(&coded[..cut], s, &mut back).is_some();
            assert!(
                !whole || (coded.len() - cut).is_multiple_of(12),
                "{spread}, {cut}"
            );
        }
    }
}

const PAGE: Shape = Shape {
    planes: 12,
    tokens: 64,
    width: 512,
};

/// Pages of 64 tokens from the dump's pages of 16.
fn pages(dir: &std::path::Path, text: &str) -> Vec<Vec<u8>> {
    let small: Vec<Vec<u8>> = (0..16)
        .map(|i| std::fs::read(dir.join(format!("held-{text}-Library-page-{i:03}.bin"))).unwrap())
        .collect();
    let run = 2 * 16 * PAGE.width;
    small
        .chunks(4)
        .map(|four| {
            (0..PAGE.planes)
                .flat_map(|p| four.iter().flat_map(move |f| f[p * run..][..run].to_vec()))
                .collect()
        })
        .collect()
}

fn read(path: &std::path::Path, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut f = std::fs::File::open(path).unwrap();
    f.read_to_end(&mut out).unwrap();
    out
}

fn write(path: &std::path::Path, bytes: &[u8]) -> [u8; 32] {
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    Sha256::digest(bytes).into()
}

fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `OM_STATE_DUMP=DIR cargo test --release -p om-drive --test page_code -- --ignored --nocapture`
#[test]
#[ignore = "needs the dumps of scripts/bench/state_bytes.py and a quiet machine"]
fn sizes_and_times() {
    let dir = std::path::PathBuf::from(std::env::var("OM_STATE_DUMP").expect("OM_STATE_DUMP"));
    let (raw_path, coded_path) = (dir.join("n3.raw"), dir.join("n3.coded"));
    for text in ["c", "d"] {
        let (mut raw_len, mut coded_len) = (0, 0);
        let mut times = [(); 5].map(|()| Vec::new());
        for raw in pages(&dir, text) {
            let coded = encode(&raw, PAGE);
            raw_len += raw.len();
            coded_len += coded.len();
            let mut back = Vec::new();
            for _ in 0..400 {
                let mut lap = |i: usize, f: &mut dyn FnMut()| {
                    let t = Instant::now();
                    f();
                    times[i].push(t.elapsed().as_secs_f64() * 1e6);
                };
                lap(0, &mut || {
                    write(&raw_path, &raw);
                });
                lap(1, &mut || {
                    let coded = encode(&raw, PAGE);
                    decode(&coded, PAGE, &mut back).unwrap();
                    assert!(back == raw);
                    write(&coded_path, &coded);
                });
                let want: [[u8; 32]; 2] = [&raw, &coded].map(|b| Sha256::digest(b).into());
                lap(2, &mut || {
                    let got = read(&raw_path, raw.len());
                    assert_eq!(want[0], <[u8; 32]>::from(Sha256::digest(&got)));
                });
                lap(3, &mut || {
                    let got = read(&coded_path, coded.len());
                    assert_eq!(want[1], <[u8; 32]>::from(Sha256::digest(&got)));
                    let mut out = Vec::new();
                    decode(&got, PAGE, &mut out).unwrap();
                    std::hint::black_box(&out);
                });
                lap(4, &mut || {
                    decode(&coded, PAGE, &mut back).unwrap();
                });
            }
        }
        let [w_raw, w_coded, r_raw, r_coded, only] = times.map(middle);
        println!(
            "held-{text}: {:.3} times smaller; microseconds a page, middle of 1600: write {w_raw:.0} raw, {w_coded:.0} coded ({:.2}); restore {r_raw:.0} raw, {r_coded:.0} coded ({:.3}); decode alone {only:.0}",
            raw_len as f64 / coded_len as f64,
            w_coded / w_raw,
            r_coded / r_raw,
        );
    }
    std::fs::remove_file(raw_path).unwrap();
    std::fs::remove_file(coded_path).unwrap();
}
