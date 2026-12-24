//! A request body, read into one buffer and charged for as it arrives (packet
//! XPORT-1, ONE_MIND.md §3.4.2.2; mended after its review R15, findings 1 and
//! 4).
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1). No
//! code from other repositories.
//!
//! The first form collected the chunks of a body and took its share of the
//! budget from the head. Both were wrong. A chunk keeps the whole read buffer
//! it was cut from alive, so a body of one-byte chunks held about forty times
//! its bytes and the budget bounded nothing; and a head that declares a body
//! and sends none held a share of 8 MiB, so eight silent clients shut out
//! every other. Here a byte is copied out of its chunk at once, the buffer
//! grows only by what the budget grants, and who sends nothing holds nothing.

use crate::limits::BODY_UNIT;
use bytes::{Buf, Bytes};
use http_body_util::BodyExt;
use hyper::body::Body;
use std::fmt;
use std::pin::pin;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// A request's body, and its share of the budget for as long as it is held.
#[derive(Debug)]
pub(crate) struct HeldBody {
    pub bytes: Bytes,
    pub share: OwnedSemaphorePermit,
}

impl std::ops::Deref for HeldBody {
    type Target = Bytes;
    fn deref(&self) -> &Bytes {
        &self.bytes
    }
}

/// Why a body was not taken.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Untaken {
    /// It is longer than one body may be.
    TooLarge,
    /// The budget has no room for more of it.
    NoRoom,
    /// The connection failed, or broke the protocol.
    Broken(String),
}

/// Permits of the budget that `n` bytes need.
fn units(n: usize) -> u32 {
    u32::try_from((n as u64).div_ceil(BODY_UNIT)).unwrap_or(u32::MAX)
}

/// Reads `body` to its end into one buffer of at most `limit` bytes. The
/// buffer's *capacity* is what is charged to `budget`, before it is allocated;
/// it doubles while there is room for that and grows by what is needed where
/// there is not. A body that declared more than the budget has left is refused
/// before a byte of it is read. What comes back is charged for its own length.
/// No clock is in here: dropping the future gives everything back.
pub(crate) async fn gather<B>(
    body: B,
    declared: Option<u64>,
    limit: usize,
    budget: &Arc<Semaphore>,
) -> Result<HeldBody, Untaken>
where
    B: Body,
    B::Error: fmt::Display,
{
    if declared.is_some_and(|n| n > limit as u64) {
        return Err(Untaken::TooLarge);
    }
    let left = budget.available_permits() as u64;
    if declared.is_some_and(|n| n.div_ceil(BODY_UNIT) > left) {
        return Err(Untaken::NoRoom);
    }
    let take = |n: u32| budget.clone().try_acquire_many_owned(n);
    let mut share = take(0).map_err(|_| Untaken::NoRoom)?;
    let mut held: Vec<u8> = Vec::new();
    let mut body = pin!(body);
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| Untaken::Broken(e.to_string()))?;
        // Trailers say nothing here.
        let Ok(mut data) = frame.into_data() else {
            continue;
        };
        let need = held.len().saturating_add(data.remaining());
        if need > limit {
            return Err(Untaken::TooLarge);
        }
        if need > held.capacity() {
            let have = share.num_permits() as u32;
            let double = need.max(held.capacity().saturating_mul(2).min(limit));
            let (to, more) = match take(units(double) - have) {
                Ok(more) => (double, more),
                Err(_) => (need, take(units(need) - have).map_err(|_| Untaken::NoRoom)?),
            };
            share.merge(more);
            held.reserve_exact(to - held.len());
        }
        while data.has_remaining() {
            let chunk = data.chunk();
            held.extend_from_slice(chunk);
            let n = chunk.len();
            data.advance(n);
        }
    }
    held.shrink_to_fit();
    let over = share.num_permits() - units(held.len()) as usize;
    drop(share.split(over));
    Ok(HeldBody {
        bytes: held.into(),
        share,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::body::Frame;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};

    const UNIT: usize = BODY_UNIT as usize;

    /// A read buffer that knows whether it is still held.
    struct Buffer(Vec<u8>, Arc<AtomicUsize>);

    impl AsRef<[u8]> for Buffer {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl Drop for Buffer {
        fn drop(&mut self) {
            self.1.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Yields `chunks` slices of `size` bytes, each cut from a buffer of its
    /// own, and remembers how many buffers were alive at once.
    struct Drip {
        chunks: usize,
        size: usize,
        alive: Arc<AtomicUsize>,
        most: Arc<AtomicUsize>,
        ends: Option<&'static str>,
    }

    fn drip(chunks: usize, size: usize) -> Drip {
        Drip {
            chunks,
            size,
            alive: Arc::default(),
            most: Arc::default(),
            ends: None,
        }
    }

    impl Body for Drip {
        type Data = Bytes;
        type Error = &'static str;
        fn poll_frame(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, &'static str>>> {
            if self.chunks == 0 {
                return Poll::Ready(self.ends.take().map(Err));
            }
            self.chunks -= 1;
            let now = self.alive.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            let buffer = Buffer(vec![b'x'; 8192], self.alive.clone());
            let slice = Bytes::from_owner(buffer).slice(..self.size);
            Poll::Ready(Some(Ok(Frame::data(slice))))
        }
    }

    fn budget(units: usize) -> Arc<Semaphore> {
        Arc::new(Semaphore::new(units))
    }

    async fn whole(
        body: Drip,
        declared: Option<u64>,
        limit: usize,
        of: &Arc<Semaphore>,
    ) -> Result<HeldBody, Untaken> {
        gather(body, declared, limit, of).await
    }

    /// R15, finding 1.
    #[tokio::test]
    async fn no_chunk_outlives_its_copy() {
        let body = drip(3 * UNIT, 1);
        let (alive, most) = (body.alive.clone(), body.most.clone());
        let of = budget(16);
        let held = whole(body, None, 16 * UNIT, &of).await.unwrap();
        assert_eq!(held.len(), 3 * UNIT);
        assert_eq!(most.load(Ordering::SeqCst), 1, "one buffer at a time");
        assert_eq!(alive.load(Ordering::SeqCst), 0);
        // Charged for what it is, and all of it comes back.
        assert_eq!((held.share.num_permits(), of.available_permits()), (3, 13));
        drop(held);
        assert_eq!(of.available_permits(), 16);
    }

    /// R15, finding 4: a body that has not come takes no room, whatever its
    /// head says; and one that does come takes its room as it comes.
    #[tokio::test]
    async fn a_share_is_taken_for_what_arrived() {
        struct Never;
        impl Body for Never {
            type Data = Bytes;
            type Error = &'static str;
            fn poll_frame(
                self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, &'static str>>> {
                Poll::Pending
            }
        }
        let of = budget(4);
        for declared in [None, Some(4 * BODY_UNIT)] {
            let mut silent = Box::pin(gather(Never, declared, 4 * UNIT, &of));
            let wait = std::time::Duration::from_millis(5);
            assert!(tokio::time::timeout(wait, &mut silent).await.is_err());
            assert_eq!(of.available_permits(), 4, "{declared:?}");
        }
        // Two of four places are gone: three units do not fit, and are refused
        // by the head where the head says so, or on the way.
        let two = of.clone().try_acquire_many_owned(2).unwrap();
        for (declared, read) in [(Some(3 * BODY_UNIT), 0), (None, 3)] {
            let body = drip(3, UNIT);
            let most = body.most.clone();
            let got = whole(body, declared, 4 * UNIT, &of).await;
            assert_eq!(got.unwrap_err(), Untaken::NoRoom);
            assert_eq!(most.load(Ordering::SeqCst) > 0, read > 0);
            assert_eq!(of.available_permits(), 2, "nothing is kept");
        }
        drop(two);
        // Where doubling does not fit and the bytes do, they are taken: 2 to 4
        // units would be over the 3 there are.
        let of = budget(3);
        let held = whole(drip(3, UNIT), None, 4 * UNIT, &of).await.unwrap();
        assert_eq!((held.len(), of.available_permits()), (3 * UNIT, 0));
    }

    #[tokio::test]
    async fn a_body_is_taken_to_its_last_byte_and_not_one_over() {
        let of = budget(8);
        for (declared, chunks, ok) in [
            (None, 10, true),
            (Some(100), 10, true),
            (None, 11, false),
            (Some(101), 0, false),
        ] {
            let got = whole(drip(chunks, 10), declared, 100, &of).await;
            match got {
                Ok(held) => assert!(ok && held.len() == 100),
                Err(e) => assert!(!ok && e == Untaken::TooLarge, "{e:?}"),
            }
            assert_eq!(of.available_permits(), 8);
        }
        let one_over = whole(drip(101, 1), None, 100, &of).await;
        assert_eq!(one_over.unwrap_err(), Untaken::TooLarge);
        let empty = whole(drip(0, 1), None, 100, &of).await.unwrap();
        assert_eq!((empty.len(), empty.share.num_permits()), (0, 0));
        let mut broken = drip(2, 10);
        broken.ends = Some("cut off");
        let got = whole(broken, None, 100, &of).await;
        assert_eq!(got.unwrap_err(), Untaken::Broken("cut off".into()));
        assert_eq!(of.available_permits(), 8);
    }
}
