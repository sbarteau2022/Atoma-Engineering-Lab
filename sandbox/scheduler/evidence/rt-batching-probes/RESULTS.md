# Batching-route probes, 2026-11-29 (LIVE-MEASURED, exploratory, not preregistered)
Device applegpu_g17s, AC power, surreal-db paused during runs, bird/fileproviderd frozen.

P1 host CPU per decode step (RT_MLX_PROFILE=1 rt_s1_gates timing Qwen3.6Cyber LC32k; new host_cpu_ms = CLOCK_THREAD_CPUTIME_ID over build+eval on the executor thread):
- decode at ctx 32769-32783 (15 steps): eval 14.4-15.5 ms wall, host_cpu 7.2-8.6 ms, build 0.6-0.8 ms, writeback 1.7-2.0 ms.
- The executor thread is busy for about half of every decode step's eval. Encode vs GPU overlap is not separated; next probe: dispatch count and mx::compile / preencoded command buffers.
- 32k prefill (16 chunks of 2048): eval sum about 26.9 s (1.29 s -> 2.13 s per chunk as context grows), so about 1.2k tok/s.

P2 two MLX GPU streams (probe_overlap.cpp): GEMM 2048x5120x17408 x4 (about 12 TFLOPS) vs 64 chained decode SDPAs at ctx 32k.
- runs: sequential 159.2 / 162.6 ms, two streams 167.9 / 160.3 ms: saving -5.5% / +1.5%. Naive multi-stream gives no overlap; concurrency would need engineered concurrent dispatch or fused scheduling.

P3 KV tier read: 32k-token prefix KV for Qwen3.6Cyber = 10 attention layers x 2 x 2 heads x 256 x 2 B x 32768 = 671 MB (+ GDN state at one boundary).
- F_NOCACHE reads of untouched model shards: 11.6-12.0 GB/s, so about 60 ms to load vs about 27 s to recompute (~400x). Page-cache effects not fully excluded (no purge without sudo).
