# Baseline evidence: mlx-lm and oMLX on the M1

Raw tool outputs behind ledger rows R-009, R-010 and R-011 of `ONE_MIND.md`
(section 9). These are baselines measured on other people's servers, not
results of this system. Protocol: `ONE_MIND.md` section 6, PR-BASE-1 with
Amendments 1 and 2. Nothing here was computed by us: every figure is one the
tool printed or returned.

## Machine and tools

- Apple M1 MacBook Air, 8 GB, macOS 27.2.1 (26B131), mains power.
- mlx-lm 0.32.2 with mlx 0.32.5 and mlx-metal 0.32.5 (Python 3.12.13).
- oMLX 0.8.5, official wheel `omlx-0.8.5-cp312-cp312-macosx_15_0_universal2.whl`
  (sha256 `97b89298…07cf`); it bundles its own mlx-lm at git `0d4d3d04`.
- Checkpoints, from Hugging Face `mlx-community`:
  - `Qwen3.5-0.8B-8bit` at revision `87e768fbfa03994095f3d14527c80c5ae70c5758`
  - `Qwen3.5-0.8B-4bit` at revision `da28692b5f139cb0ec58a356b437486b7dac7462`

## What is where

| Folder | Ledger row | What it holds |
|---|---|---|
| `mlx-lm/` | R-009 | `mlx_lm.generate` output, 1k and 4k prompts, both checkpoints, runs 0 (warm-up) to 5 |
| `omlx/default_guard_balanced/` | R-010 | oMLX at its default settings: every request refused (HTTP 507) |
| `omlx/guard_aggressive/` | R-010 | oMLX with `--memory-guard aggressive` (Amendment 1), 1k and 4k, and its built-in benchmark's answer |
| `amendment2/mlx-lm/` | R-011 | mlx-lm at 8k, 16k and 32k |
| `amendment2/omlx/` | R-011 | oMLX at 8k, 16k and 32k, SSD cache off, cache store off per request |
| `scripts/` | all | the driver scripts as they were run from `~/baselines` on the M1 |

File names are `Qwen3.5-0.8B-<8bit|4bit>_<prompt>_run<0-5>` with `.txt` for
mlx-lm (the tool's own stdout) and `.json` for oMLX (the response body, or
the error body where the server refused). `state_before.txt` and
`state_after.txt` are power, free memory and swap around each server's run.

## Prompts

Not copied: each is the first N bytes of `ONE_MIND.md` at a named commit.

- 1k and 4k: first 4,000 and 16,000 bytes at commit `651cb11`.
- 8k, 16k and 32k: first 32,000, 64,000 and 127,000 bytes at commit `ed16d2f`;
  their sha256 are in `amendment2/prompts.sha256`.

## Left out or changed

- The local oMLX API key file is not here, and no file here contains its
  value (checked before the commit). The scripts read it from a file.
- `omlx/device-info.json`: the `owner_hash` value is replaced by `[REDACTED]`.
- No model weights, virtual environments or wheels.
- The 1k and 4k mlx-lm runs were driven by a shell loop that was not saved as
  a script; the command is in ledger row R-009.

## Verify

    cd evidence/baselines/m1 && shasum -a 256 -c MANIFEST.sha256
