# ROWS-PROF-M1 on the M1, 2026-12-22, untimed

PR 117 head `54c6948752d48a998afe9cd6b1a596f8abb74b5906df9d90493416df7ca97ede` (claude/project-thread-yebbp2), built in a worktree of the commit itself (`build.log`). Packet rows-profile-m1-2026-12-22. Swap 1.05 GB at the start, 1.5 to 1.6 GB during; no other server running. Scripts in `src/`: `rowsprof.sh` (the sitting), `rowsprof_read.py` (medians), `rowsprof_spot.py` (token check).

Per width: `om-server --listen 127.0.0.1:4879 --engine mlx --model M --tokenizer-dir M --run-dir /tmp/rowsprof-Q-prof --step-profile` (`commands.txt`), the INF-1 prompts (`git show 651cb11:ONE_MIND.md`, sha256 in `env.txt`), client `scripts/bench/inf1_client.py now`: warm-up, then 4000 bytes at 1, 2, 4 streams, then 16000 at 1, 2, 4. Stderr in `Q.stderr`, client JSON in `Q.jsonl`, the stderr line count before and after each cell in `Q.marks`. Then the same server without `--step-profile`, warm-up and 4000 at 1, 2, 4 (`Q.plain.*`).

Steady part, as read here (`medians.txt`): width 1 is the run_seq lines with L=1 (decode; the L>1 prefill lines are left out) in the six cells after the warm-up; widths 2 and 4 are the `rows_in_one_pass=2` and `=4` lines in those cells. Width-1 decode steps are almost all `overlap=1` (the step was enqueued ahead), where `graph_nodes` is printed as 0 and `wait_ms` is near 0.

Token check (`spot.txt`): every 4000-byte request at widths 1, 2, 4 (1 + 2 + 4) has the same text and usage profiled as unprofiled, at both widths: 7 of 7.
