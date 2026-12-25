// Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
// No source counterpart.
//
// Test-only entry points of the engine. They exist in a build with
// -DRT_TESTING and in no other: a production engine has no way to break its
// own invariants on request.
//
// Why they exist (audit finding F11). The sticky engine fault is latched when
// an internal invariant breaks. Nothing a caller can legitimately do reaches
// those paths, so without these hooks they were reviewed and never run. Each
// hook corrupts one piece of real bookkeeping; the engine then meets the
// corruption on its normal path and must latch, refuse and report. A hook
// never writes the fault itself.
#ifndef RT_TESTING_H
#define RT_TESTING_H

#ifdef RT_TESTING

#include "rt_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Forget the pins of the first page pinned by the oldest ticket that is
 * queued and has not started. When that ticket's step ends, the unpin fails
 * ("worker: unpin failed after the step"). */
#define RT_TESTING_BREAK_LOSE_PAGE_PIN 1u
/* Erase the oldest queued, not started ticket from the ticket map and leave
 * its id in the queue. The worker then finds a queued ticket that does not
 * exist ("worker: queued ticket is missing from the ticket map"). The
 * erased ticket's pins and its in-flight slot are lost, as they would be. */
#define RT_TESTING_BREAK_DROP_QUEUED_TICKET 2u
/* Packet SV-7, ONE_MIND.md §8.4.9. Flip one byte of one allocated page or
 * snapshot and do not update the digest recorded at the write. The next
 * checked read (a RT_MODE_DETERMINISTIC step, or a read while
 * digest_check_enabled is set) refuses. Production builds have no symbol. */
#define RT_TESTING_CORRUPT_PAGE_BYTE 3u
#define RT_TESTING_CORRUPT_SNAPSHOT_BYTE 4u

/* Applies one break. RT_INVALID_ARGUMENT for an unknown `what`; RT_NOT_READY
 * when no queued, not started ticket exists (hold the worker first: park the
 * completion callback of an earlier ticket, in inline completion mode). On
 * success *ticket is the ticket that was broken. */
int32_t rt_testing_break(rt_engine* engine, uint32_t what, uint64_t* ticket, rt_error* err);

/* The next time the execution thread hands a finished ticket to the completion
 * thread (RT_COMPLETION_DETACHED), the hand-over fails as it does when host
 * memory is exhausted: the queue of owed callbacks cannot grow (std::bad_alloc
 * from the real code path, before the real push). Nothing else is touched and
 * nothing is written to the fault; the engine has to meet the failure on its
 * normal path and fault itself. One-shot. RT_INVALID_ARGUMENT unless the
 * engine is in RT_COMPLETION_DETACHED. */
int32_t rt_testing_fail_handover(rt_engine* engine, rt_error* err);

/* hold != 0: the completion thread stops taking tickets out of the owed queue
 * (it stays idle, not inside a callback) until it is called again with
 * hold == 0. Finished tickets then pile up in the queue with the completion
 * thread idle, a state that otherwise lasts only an instant; it is what the
 * hand-over fallback must wait out (owed empty AND the completion thread
 * idle). Nothing else is touched; delivery after the release is the normal
 * path. Stopping the engine overrides the hold. RT_INVALID_ARGUMENT unless the
 * engine is in RT_COMPLETION_DETACHED. */
int32_t rt_testing_hold_completer(rt_engine* engine, uint32_t hold, rt_error* err);

/* Packet SV-7, ONE_MIND.md §8.4.9. `what` is RT_TESTING_CORRUPT_PAGE_BYTE or
 * RT_TESTING_CORRUPT_SNAPSHOT_BYTE. `index` is the pool slot. The stored
 * digest is left as the write recorded it. */
int32_t rt_testing_corrupt_byte(rt_engine* engine, uint32_t what, uint32_t index, rt_error* err);

/* Outside audit 2026-12-19, ONE_MIND.md 8.4.21. How many times the engine has
 * told its executor that a pool is about to change (Executor::pools_changed:
 * the MLX executor drops the step it holds ahead).
 * A pool call that is refused must leave it where it was. 0 for NULL. */
uint64_t rt_testing_pool_changes(rt_engine* engine);

/* ESY-12. While set, each pass the MLX executor enqueues ahead on the CPU makes
 * this call, on its stream, and is not finished before the call returns. NULL
 * ends it. Only in builds with the MLX executor. */
void rt_testing_in_ahead(void (*call)(void));

#ifdef __cplusplus
}
#endif

#endif /* RT_TESTING */
#endif /* RT_TESTING_H */
