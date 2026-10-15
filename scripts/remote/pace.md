# PACE Phoenix — what actually works (verified 2026-09-16)

The handoff's section 3 was written blind. This file is what a session on Phoenix
found on contact. Update it when something here stops being true.

## Where things are

| what | where | why |
|---|---|---|
| checkout | `/storage/project/r-ag117-0/avandevoorde3/cs6222-proj/edgekv` (group project share, 1 TB, ~300 GB free) | dax put it here; `~/r-ag117-0/...` is a symlink to the same place |
| `.venv` (sim, tests, `check.sh`) | in the checkout | made by `scripts/bootstrap.sh`; uv found its own 3.11, no module needed |
| vLLM env | `/storage/scratch1/7/avandevoorde3/uv_envs/edgekv-vllm` | **vllm 0.29.0, torch 2.13.0 (cu13), python 3.12.8**; installed on the login node with `uv pip install vllm pyyaml numpy` — the wheel bundles its CUDA libs, no `module load cuda` needed |
| HF cache | `/storage/scratch1/7/avandevoorde3/hf_home` (`HF_HOME`) | already held **Qwen/Qwen2.5-7B-Instruct** (15 GB). No HF token on this account, so gated Llama-3.1-8B-Instruct could not be fetched — see "model" below |
| Rust | `/storage/scratch1/7/avandevoorde3/{rustup,cargo_home}` | system cargo 1.84 is too old for TraceLab's `edition2024` deps; rustup-installed stable, `--no-modify-path` |
| `session_runner` | `/storage/scratch1/7/avandevoorde3/cargo_target/tracelab/release/session_runner` | built from `third_party/TraceLab/replay` |
| corpora / CSVs | `/storage/scratch1/7/avandevoorde3/edgekv_data/` | enwik9 (replay text pool), TraceLab CSV exports |
| run logs | `results/raw/pace/` (gitignored) | `slurm-<jobid>.out`, prefill progress JSON |

`source scripts/remote/pace/env.sh` sets all of this (`HF_HOME`, `PY`, `PYTHONPATH`, cargo
paths, `VLLM_ENABLE_V1_MULTIPROCESSING=0`). Every sbatch script sources it.

Quotas: home is 20 GB (70% used before we started — keep everything out of it);
scratch 15 TB; project share group-quota'd at 1 TB. `pace-quota` shows all three.

## Model

**Qwen2.5-7B-Instruct, not Llama-3.1-8B-Instruct.** Llama is gated on HuggingFace and
this account has no token; accepting Meta's licence is dax's call, not a session's.
The handoff names Qwen2.5-7B as the fallback and it is already in
`literature_defaults.yaml` (config-derived 57,344 B/token vs Llama's 131,072 — a
2.29× smaller KV per token, from 4 KV heads × 28 layers vs 8 × 32). **F-2's byte
table must be re-derived** for whichever model E2 finally uses; the measured
`kv_bytes_per_token` in `calibration/pace_gpu.yaml` is the input to that.

To add Llama later: `huggingface-cli login` (token in `$HF_HOME/token`), then
`sbatch --export=ALL,MODEL=meta-llama/Llama-3.1-8B-Instruct scripts/remote/pace/calib_gpu.sbatch`
with `HF_HUB_OFFLINE=0` for that one run.

## Slurm

Accounts this user can charge: `gts-ag117` (used by dax's own jobs), `gts-ag117-prism`,
`gts-apadmanabh3`. QOS: `embers` (free, preemptible, **8 h max wall**, priority 0) and
`inferno` (charged). **Use `embers` for edgekv** — dax's rule. Dax's own chemgraph /
atomagents / biomni jobs run on `gpu-rtxpro-blackwell`; **never touch those, and stay off
that partition** so our jobs never compete with them.

GPU partitions (3-day max): `gpu-a100` (2 or 8 × A100), `gpu-h100`, `gpu-h200`, `gpu-l40s`
(8 × L40S 48 GB), `gpu-v100` (32 GB, too old for vLLM 0.29's kernels), `gpu-rtx6000`
(Turing 24 GB, avoid). `sinfo %t` says "mix" for a node whose GPUs are all taken, so
use `scripts/remote/pace/gpu_free.sh` to see real free GPUs per node before choosing.
Slurm accepts a partition *list*; `calib_gpu.sbatch` submits to
`gpu-h100,gpu-h200,gpu-a100,gpu-l40s` and records which GPU it got in the YAML.

```bash
scripts/remote/pace/gpu_free.sh | awk -F'free=' '{split($2,a,"/"); if (a[1]>0) print}'
sbatch scripts/remote/pace/calib_gpu.sbatch        # tasks 1-3, ~20 min on a GPU
squeue -u $USER -o "%.10i %.12P %.8q %.20j %.4t %.10M %R"
```

Interactive: `salloc --account=gts-ag117 --qos=embers --partition=gpu-l40s --gres=gpu:1
--cpus-per-task=8 --mem=64G -t 01:00:00` then `srun --pty bash`. Preemption on embers
is a requeue; every benchmark here is restartable (`--progress`) or under a minute.

`nvidia-smi` is not on the login nodes. Login node CPU work is tolerated (the CSV
export, cargo build and the 1.1 GB trace fetch all ran there without complaint).

## Data

`scripts/bootstrap.sh` + `third_party/agentic-kv-cache/fetch_data.sh` + a `curl` of the two
TraceLab v0.0.2 release assets (no `gh` on PACE; URLs are in `data/manifest.yaml`) gave
`verify_data.sh` → `0 mismatched, 0 missing, 0 unpinned` and `check.sh` → `PASS` with
no manual fixes. That is the cold-clone acceptance test from `docs/07-github-setup.md`,
passed on a second machine.

## Corrections to the handoff's section 3

- No `module load python` needed: `bootstrap.sh` (uv) manages its own interpreter.
- No `module load cuda` needed for vLLM: the pip wheel is self-contained.
- `gh` is not installed; `curl` the release URLs from the manifest instead.
- System `cargo` (1.84) cannot build `session_runner`; use the rustup toolchain in scratch.
- The 2026-09-16 `session_runner` was built with `gcc/12.3.0` loaded and links Spack's
  libstdc++/libz under `/usr/local/pace-apps`, so it is Phoenix-only. Build with `module purge`
  for a binary that runs on any RHEL 9 node (verified 2026-10-14); recipe in `docs/19-session-runner-on-ice.md`.
