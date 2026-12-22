# The Liar's Chatroom — participant kit (final, kit v19)

One model, fully offline: **Qwen3.5-9B, Q4_K_M GGUF, served by a pinned llama.cpp build on local GPUs.**
No internet, no hosted or closed APIs, no labels read, no hand labelling.

## Run

```bash
python predict.py --input <cases.csv> --output <predictions.csv>
```

- Default config: `configs/final.json` (no other flag needed).
- Output: CSV with header `id,label`, one row per input id, same ids as the input.
- `predict.py` starts one `llama-server` per visible GPU itself (`autostart`), waits for them, runs, and stops them on exit.
- Exit code 0 and a complete CSV even on failure: if a server or a row fails, every unanswered row gets a fallback label (the commonest predicted label), and the traceback is printed.
- Optional code self-check (no GPU, no downloads): `bash setup.sh`.

## Files to place next to `predict.py` (too large for this repo)

| Path in the kit folder | What | Identity |
|---|---|---|
| `eligible-models/Qwen3.5-9B-Q4_K_M.gguf` | model weights, 5.7 GB | sha256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`; from Hugging Face `unsloth/Qwen3.5-9B-GGUF`, revision `3885219b6810b007914f3a7950a8d1b469d598a5`, file `Qwen3.5-9B-Q4_K_M.gguf` |
| `runtime/` (`runtime/bin/llama-server` + libs) | llama.cpp commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`, CUDA 12.8 Linux x86-64 bundle, 1.1 GB | per-file sha256 in `runtime/runtime.sha256.json`; build notes in `runtime/BUILD_INFO.txt`; licences in `runtime/licenses/` |

`predict.py` checks the GGUF sha256 before every run and refuses a different file.
The runtime folder can also be given with `LIARS_RUNTIME=/path/to/runtime`.

Base model: `Qwen/Qwen3.5-9B` revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, Apache-2.0,
**9,653,104,368 parameters** (every stored tensor counted, vision and MTP heads included; ≤ 15B).
Manifest: `runs/eligible_base_qwen35_manifest.json`.

## Hardware and time

- Tested target: **Kaggle 2×T4 (15 GB each), driver 580.178, internet off.** Also tested on single RTX 4060 Ti / 5060 Ti.
- Needs Linux x86-64, NVIDIA GPU(s) with ≥ 11 GB VRAM each, Python 3.10+ (standard library only), `nvidia-smi`.
- **Please put the GGUF on local disk (not a network mount) if possible.** Model load speed depends on disk speed:
  on Kaggle one run had both servers healthy at 235 s, while a run reading the GGUF from a freshly created network
  dataset never finished loading in 25 min (slow network storage). Since v18 the kit first reads the model file once
  sequentially into the page cache (`_prewarm`, progress line every 30 s with MiB/s), never restarts a server that is
  still loading, and allows up to `startup_seconds` = 2400 s for start-up.
- Start-up time counts against the 90-min budget; slower start-up only shortens thinking caps.
- Time guard: `time_limit_seconds` 5400 (90 min), `reserve_seconds` 600. The kit measures tokens/s while it runs and
  lowers the per-row thinking cap (3000 by default) so that all rows finish before 80 min. To change the budget,
  edit those two keys in `configs/final.json`.

## Recipe (configs/final.json)

Greedy decoding (temperature 0), one chain, thinking on with a cap of 3000 tokens, early stop when the model's
reasoning reaches a wrap-up header (`Conclusion:**`, `Verification:**`, `Final Check:**`, …) followed by a forced
short answer, 16 parallel slots per GPU, deterministic code-side pre-annotation of times (L0). Method and evidence:
the top-level `README.md`.

## Layout

```
predict.py            entry point (only module that reads inputs)
configs/final.json    shipped recipe
liars/                prompt, L0 annotations, llama.cpp client, autostart + time guard (kit.py)
scripts/check_*.py    self-tests (setup.sh runs 3; check_kit also needs a case file at runs/lock400.csv, e.g. a copy of ../evidence/inputs/syn_eval.csv)
runs/*.json           model eligibility manifests
```
