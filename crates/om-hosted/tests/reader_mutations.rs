//! No answer makes the response reader panic, and what it reads does not
//! depend on the pieces the bytes came in (prediction A1 of
//! `evidence/crate-audit/om-hosted/PREREG.txt`). Seeded: good answers with
//! bytes changed, cut and repeated. `OM_HOSTED_MUTATIONS` sets how many.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).

use om_hosted::http1::{read_response, Deadline, HttpError, Response, Wire};
use std::io::{Read, Write};
use std::time::Duration;

struct Pieces<'a>(&'a [u8], usize);

impl Read for Pieces<'_> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = b.len().min(self.1).min(self.0.len());
        b[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        Ok(n)
    }
}

impl Write for Pieces<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Wire for Pieces<'_> {
    fn read_within(&mut self, _: Duration) -> std::io::Result<()> {
        Ok(())
    }
    fn write_within(&mut self, _: Duration) -> std::io::Result<()> {
        Ok(())
    }
}

/// splitmix64.
struct Seeded(u64);

impl Seeded {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

fn good() -> Vec<Vec<u8>> {
    let head = "HTTP/1.1 200 OK\r\n";
    let chunked = format!("{head}Transfer-Encoding: chunked\r\n\r\n");
    [
        format!("{head}Content-Type: a/b\r\nContent-Length: 5\r\n\r\nhello"),
        format!("{chunked}2\r\nhe\r\n3;x=y\r\nllo\r\n0\r\nT: t\r\n\r\n"),
        format!("{chunked}1;{}\r\nx\r\n0\r\n\r\n", "e".repeat(1021)),
        format!("{chunked}1\r\nx123456789\r\n0\r\n\r\n"),
        "HTTP/1.0 404\r\nContent-Encoding: identity\r\n\r\nbody to the end".to_string(),
        "HTTP/1.1 204 No Content\r\nA: \t b \t\r\n\r\n".to_string(),
    ]
    .into_iter()
    .map(String::into_bytes)
    .collect()
}

fn mutate(rng: &mut Seeded, from: &[u8]) -> Vec<u8> {
    const LIKELY: &[u8] = b"\r\n\0 \t:;0123456789abcdefgHTP/.,-";
    let mut b = from.to_vec();
    for _ in 0..=rng.below(3) {
        if b.is_empty() {
            break;
        }
        let at = rng.below(b.len());
        let run = 1 + rng.below(12).min(b.len() - at - 1);
        match rng.below(5) {
            0 => b[at] = LIKELY[rng.below(LIKELY.len())],
            1 => b[at] = rng.below(256) as u8,
            2 => drop(b.drain(at..at + run)),
            3 => b.truncate(at),
            _ => {
                let again = b[at..at + run].to_vec();
                b.splice(at..at, again);
            }
        }
    }
    b
}

fn read(bytes: &[u8], piece: usize, max: usize, has_body: bool) -> Result<Response, HttpError> {
    let deadline = Deadline::after(Duration::from_secs(600));
    read_response(&mut Pieces(bytes, piece), &deadline, max, has_body)
}

#[test]
fn no_answer_panics_and_the_pieces_do_not_matter() {
    let many = std::env::var("OM_HOSTED_MUTATIONS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(20_000u32);
    let seeds = good();
    let mut rng = Seeded(0x0a1d17);
    let (mut read_well, mut refused) = (0u32, 0u32);
    for case in 0..many {
        let seed = rng.below(seeds.len());
        let answer = mutate(&mut rng, &seeds[seed]);
        let max = [4, 64, 1 << 16][rng.below(3)];
        let has_body = rng.below(8) != 0;
        let whole = read(&answer, usize::MAX, max, has_body);
        for piece in [1, 1 + rng.below(16), 1 + rng.below(1100)] {
            assert_eq!(
                read(&answer, piece, max, has_body),
                whole,
                "case={case} piece={piece} answer={:?}",
                String::from_utf8_lossy(&answer)
            );
        }
        match whole {
            Ok(_) => read_well += 1,
            Err(_) => refused += 1,
        }
    }
    println!("answers={many} read={read_well} refused={refused}");
    // The changes reach both sides of the reader.
    assert!(read_well > many / 20 && refused > many / 20);
}
