# Reproducing the E6 vLLM ablations on PACE

This guide covers the live smoke run, 30-cell pilot, and full single-seed ablation matrix. The live runner can build the vLLM environment and execute a smoke check or the full matrix from one command. The pilot uses a parallel Slurm array; the full matrix uses one GPU allocation and runs its cells serially.

## One-command live run

From the repository root on PACE, run the two-cell baseline/EdgeKV smoke test:

```bash
bash scripts/remote/pace/e6_ablation_live.sh
```

It builds vLLM 0.33 if needed, caches the model under `~/scratch/edgekv`, requests an interactive GPU allocation, runs the LRU and EdgeKV arms, and creates a report. To run the full serial matrix instead:

```bash
bash scripts/remote/pace/e6_ablation_live.sh --matrix
```

The runner defaults to account `coc`, QoS `coc-ice`, CPU partition `coc-cpu`, and GPU partition `ice-gpu`. Override these with `SBATCH_ACCOUNT`, `QOS`, `CPU_PART`, `GPU_PART`, or `GPU_CONSTRAINT` if your allocation differs. Set `RUN_TAG` to label a run. Each run uses a per-user environment, uv cache, and Hugging Face cache under `~/scratch/edgekv`; scratch is used because the ICE home quota may be small.

## What is being compared

The five arms separate placement and fetch behavior:

| Arm | Placement | Fetch | Meaning |
| --- | --- | --- | --- |
| `lru` | Stock | Stock | vLLM prefix-cache baseline |
| `tiering_lru` | Stock | Stock | Stock LRU with the emulated remote tier |
| `edgekv_place_stock_fetch` | EdgeKV | Stock | EdgeKV placement with stock fetch behavior |
| `edgekv_stock_place_fetch` | Stock | EdgeKV | Stock placement with EdgeKV fetch behavior |
| `edgekv_proactive` | EdgeKV | EdgeKV | Full proactive EdgeKV policy |

The component arms also use proactive mode. For reports that span old and new run directories, pass `--edgekv-mode proactive` to keep the stock baselines and select proactive EdgeKV cells.

The three gap profiles are `lab_mid`, `lab_fast`, and `stress_1s`. TTFT cells generate one output token; throughput cells generate 64. The gap profiles are simulator inputs. The remote tier is link-shaped and local to the compute node; this experiment does not measure a second physical KV server or a real network path.

## Before submitting

Run these commands from the repository root on a PACE login node, after checking out the branch/commit you want to reproduce:

```bash
git status --short
git rev-parse HEAD
```

The GPU jobs need the vLLM 0.33 environment and calibration files. The default environment path is:

```text
/storage/project/r-ag117-0/avandevoorde3/uv_envs/edgekv-vllm033
```

It must contain a `.complete` marker. `scripts/remote/pace/env.sh` sets the PACE Hugging Face cache and Python environment. The default model is `Qwen/Qwen2.5-7B-Instruct`; it must be available in the configured offline HF cache. The runner selects a calibration with `CALIB=auto`; check that the calibration YAMLs are present under `calibration/` for the GPU class you request.

PACE account/QoS/partition settings vary by user. For the ICE allocation that has worked for this project, provide them explicitly:

```bash
export SBATCH_ACCOUNT=coc
export QOS=coc-ice
export PART=ice-gpu
export REPORT_PART=coc-cpu
export CONSTRAINT='H100|H200|A100-80GB|A100-40GB|A40|L40S'
```

Use the account, QoS, partitions, and GPU constraints assigned to your own PACE account if they differ. The report job is submitted to `REPORT_PART`; the pilot wrapper defaults it to `coc-cpu`.

## Pilot: 30 parallel cells

Submit the pilot and its report job:

```bash
bash scripts/remote/pace/e6_ablation_pilot.sh
```

The pilot covers 5 arms × 3 gap profiles × 2 output lengths at 6 sessions. It submits array tasks `0-29`; `ARRAY_CAP` controls the maximum number running at once and defaults to 6. Every array task requests one GPU and starts its own vLLM server. Set a lower cap if the account has a smaller concurrent-GPU limit:

```bash
ARRAY_CAP=2 bash scripts/remote/pace/e6_ablation_pilot.sh
```

The wrapper prints `pilot_tag`, `array_job_id`, and `report_job_id`. Save these values. The report is submitted with an `afterany` dependency, so it runs once the array ends even if some cells fail. Give each new run a fresh tag; this keeps its data and report separate:

```bash
PILOT_TAG=e6pilot_myname_20261125 \
  bash scripts/remote/pace/e6_ablation_pilot.sh
```

## Full matrix: serial cells on one GPU

After the pilot confirms the configuration works, submit the full matrix:

```bash
bash scripts/remote/pace/e6_ablation_matrix_submit.sh
```

It requests one GPU for 10 hours by default. The GPU allocation runs 5 arms × 3 gap profiles, with one TTFT cell and four throughput loads (2, 4, 6, and 8 sessions) per arm/profile: 75 cells for one seed. Cells run serially, reusing the allocation; they do not run as separate array tasks. The script preserves progress in a CSV and stops before the allocation limit to leave a 15-minute shutdown margin.

To set a fresh tag and an explicit time limit:

```bash
MATRIX_TAG=e6matrix_myname_20261125 TIME=10:00:00 SEED=0 \
  bash scripts/remote/pace/e6_ablation_matrix_submit.sh
```

For multiple seeds, the matrix job accepts plus-separated seed values through `SEED` (for example, `SEED=0+1`). More seeds add all cells for each seed and may require a longer allocation; check the 10-hour limit and progress file before requesting a larger time.

## Compact 30-cell matrix: five parallel arm workers

To run the shorter comparison, use the separate compact launcher:

```bash
bash scripts/remote/pace/e6_ablation_30_submit.sh
```

It submits five Slurm array tasks at once, one per arm. Each worker gets one L40S GPU and a 16-hour allocation, then runs that arm's six cells in sequence:

- `lab_mid` and `stress_1s`
- one-token TTFT at 8 sessions
- 64-token throughput at 2 and 8 sessions

That is 5 arms × 2 gap profiles × 3 conditions = 30 cells. The L40S constraint keeps the GPU class consistent across arms. If L40S is unavailable or your account uses a different constraint, set `GPU_CONSTRAINT` before submitting. The five jobs can wait in the queue independently, and PACE account or partition limits may keep fewer than five running at once.

The launcher freezes the `src/` snapshot and campaign settings under the tag. If a worker is interrupted or a cell fails, submit the same tag to resume; successful cells are skipped, and missing or unsuccessful cells are retried:

```bash
bash scripts/remote/pace/e6_ablation_30_submit.sh --resume e6matrix30_YYYYMMDD_HHMMSS
```

The first run prints the actual tag and worker/report job IDs. You can also resume by setting `MATRIX_TAG` to that tag and running the script without arguments. Resume requires the same model, link, cache sizes, environment, Slurm account/partition/constraint, and other recorded settings; use a new tag for a changed setup. The wrapper rejects a settings mismatch rather than mixing runs.

Per-arm progress is saved at `results/raw/pace/ablation_progress/TAG_ARM.csv`; raw vLLM run artifacts remain under `results/raw/pace/runner/TAG_*`. Each run logs the allocated GPU name and memory in the Slurm output, `allocation.json`, and `run.json`. The report job runs after the five workers finish and writes the compact design's expected-cell completeness table and plots to `results/e6_ablation/TAG/`.

Set account and QoS values if needed, just as for the other PACE wrappers:

```bash
SBATCH_ACCOUNT=coc QOS=coc-ice PART=ice-gpu REPORT_PART=coc-cpu \
  GPU_CONSTRAINT=L40S bash scripts/remote/pace/e6_ablation_30_submit.sh
```

The matrix wrapper prints `matrix_tag`, `gpu_job_id`, and `report_job_id`. It also snapshots `src/` at submission, so the queued job runs the code captured for that tag.

## Monitor jobs and locate outputs

```bash
squeue -u "$USER"
sacct -j GPU_JOB_ID,REPORT_JOB_ID --format=JobID,State,Elapsed,ExitCode
```

Slurm stdout is written under `results/raw/pace/slurm-*.out`; per-run server, simulator, and JSON artifacts are under:

```text
results/raw/pace/runner/TAG_*/
```

The GPU Slurm output includes `nvidia-smi` output and the selected calibration. Use it to identify the GPU assigned to each pilot task. For the matrix, all cells share the GPU allocation, so its single Slurm log identifies the GPU used for the run.

The dependent report job writes:

```text
results/e6_ablation/TAG/run_summary.csv
results/e6_ablation/TAG/completeness.csv
results/e6_ablation/TAG/excluded_runs.csv
results/e6_ablation/TAG/*.png
results/e6_ablation/TAG/*.pdf
```

Review `completeness.csv` and `excluded_runs.csv` before interpreting plots. The report is attempted after failed GPU jobs too, so a completed report does not by itself mean every cell succeeded.

## Rebuild the report

If you have the run directories but want to regenerate plots, use the same plotting module from the repository root:

```bash
EDGEKV_ROOT="$PWD" PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m edgekv.analysis.e6_ablation_figs \
  --runs-glob 'results/raw/pace/runner/TAG_*' \
  --out 'results/e6_ablation/TAG'
```

On PACE, use the project Python environment from `scripts/remote/pace/env.sh` if system `python` does not have the plotting dependencies installed.

## Reproducing or continuing a run

- Record the git commit, tag, Slurm job IDs, account/QoS, partition, constraint, and chosen model.
- Keep `results/raw/pace/runner/snapshots/TAG_src/`; it records the source snapshot used by submitted jobs.
- Use a new tag for a clean rerun. The matrix's `TAG_progress.csv` documents which serial cells completed and their exit codes.
- If a GPU run was preempted or failed, inspect its `results/raw/pace/slurm-*.out`, per-run `server.log`/`simdrive.log`, and the report completeness table before resubmitting missing work.
- Copy the complete `results/raw/pace/runner/TAG_*` directories and `results/e6_ablation/TAG/` report directory off PACE to preserve the raw data and reproducible figures.
