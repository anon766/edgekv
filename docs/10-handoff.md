# Handoff — state of play and next actions

**Written 2026-09-16 by the laptop session, for a Claude Code session on PACE.
Updated 2026-09-17 by that PACE session — see §7 for what it did and what is left.**
This file is point-in-time; `CLAUDE.md` is the durable context. Update this file at
every handoff, and append rather than overwrite when history matters.

Working solo until teammates join at the next class. Do not wait on them.

---

## 1. Where Phase I stands — the freeze checklist

`docs/00-hypothesis.md` must be frozen before any E2 run. Five items block it:

| # | item | status | owner |
|---|---|---|---|
| F-1 | Fill the "assumed" columns of `docs/02-sota-matrix.md` for TokenCake, CacheScout, CacheTTL | **not started** | dax — reading, not Claude |
| F-2 | Working set → capacity axis | **DONE** — `experiments/F2-working-set/result.md` | — |
| F-3 | Retimed gap attribution → tool-duration axis | **DONE**, with sensitivity sweep — `experiments/F3-retimed-gaps/result.md` | — |
| F-4 | One real link measurement | **BLOCKED off-campus** (needs GT VPN); script fixed and tested | dax, from laptop on VPN — or from campus |
| F-5 | Write numbers into P1–P4 and thresholds into F1–F4 | not started; depends on F-1..F-4 | dax |

### What F-2 and F-3 established, in one paragraph each

**F-2.** LRU miss-ratio curve on AgentX (120 sessions) has its knee at ~30,000 blocks.
At the **measured** 57,344 B/token (Qwen2.5-7B, E1), 8,000 blocks is ~29 GB: a Jetson
Orin 8 GB reaches ~22% hit rate, a 3090 ~35%, an A100 ~77%. (An earlier draft said
"~60% for an A100", using Llama's config-derived 131,072 — wrong by 17 points at the
measured geometry, and corrected in `experiments/F2-working-set/result.md`.) Small
edge devices sit deep in the steep region under either model. The knee moves with session
count (~20k at 40 sessions), so E2 sweeps `(device capacity, n_sessions)` jointly.

**F-3.** Retiming tool-call gaps to lab timescales moves recompute mass completely
out of the `<10s` bucket (53% → 0%) and pushes the share past a 5-minute TTL from
**9.0% to 64.7–92.6%**. That number is robust to the human-pause threshold (≤5.4 pt
spread across a 5-point sweep, coding baseline exactly 9.0% throughout) and involves
no network model — so it is **safe for F-5**. Hit-rate *magnitudes* are **not**: a
residual request-rate confound is measured at ~21 points, larger than any effect we
would claim. The regime ordering `lab_fast > lab_mid > lab_slow` holds at every real
threshold but inverts if human pauses are not split off, so it is citeable only with
that dependency stated.

## 2. What the PACE session is for

**The GPU-side half of E1 calibration.** Everything the laptop cannot do. None of it
is blocked on the freeze — calibration is measurement, not policy evaluation.

The simulator's cost model (`src/edgekv/sim/cost.py`) needs four things it currently
takes from `calibration/literature_defaults.yaml`, which is **UNCALIBRATED** by
definition. Each replaces a guess with a measurement:

**Status 2026-09-17: tasks 1–3 DONE (`calibration/pace_gpu.yaml`, measured on an L40S
with Qwen2.5-7B); task 4 measured, see §7.** The table below is the original brief.

| # | measurement | why it matters | writes |
|---|---|---|---|
| 1 | **KV bytes/token from a live engine** | F-2's entire byte axis is scaled by this. Config says 128 KB/token for Llama-3.1-8B; GQA and KV quantisation change it by integer factors. One wrong factor rescales every "does this regime occur" claim | `calibration/pace_gpu.yaml: models` |
| 2 | **Prefill time vs. context length**, fitted `t = a·nᵇ` with raw points kept | Recompute cost. Superlinear — a linear fit flatters every policy equally and hides the effect E2 looks for. Sweep 1k → 200k tokens (AgentX p90 input is 204k) | `calibration/pace_gpu.yaml: prefill` |
| 3 | **HBM↔DRAM copy bandwidth**, pinned and pageable | The `server_dram` tier cost. Measure through a real copy, not a spec sheet | `calibration/pace_gpu.yaml: tiers` |
| 4 | **The APC validation gate** — TraceLab slice through real vLLM with prefix caching on, vs. our simulator | **The experiment that makes the simulator believable.** Gate: simulated hit rate within ~5 points of measured, or fix the simulator first. Every later E2 number inherits this error bar | `experiments/E1-calibration/result.md` |

Do them in that order. 1 is quickest and most load-bearing; 4 is the biggest.

### What NOT to do on PACE

- **Do not run policy comparisons.** The freeze rule. Characterization only.
- **Do not edit the predictions in `docs/00-hypothesis.md`.** That is F-5 and it is
  dax's.
- **Do not run the CPU simulations there.** They take minutes on the laptop; cluster
  queue time is for GPUs.
- **Do not hand-edit `calibration/*.yaml`.** Write a benchmark under
  `src/edgekv/calib/` that emits it, so the number has a reproducible origin.

## 3. Setting up on PACE

**Superseded 2026-09-17 by `scripts/remote/pace.md`**, which records what actually
worked. Short version: the checkout is on the group project share, not scratch; no
`module load` is needed for python (uv) or CUDA (the vLLM wheel is self-contained);
`gh` is absent (curl the manifest URLs); system `cargo` is too old (rustup in scratch);
the model is **Qwen2.5-7B-Instruct** because Llama is gated and there is no HF token;
jobs go to `embers` on `gpu-h100,gpu-h200,gpu-a100,gpu-l40s` with a GPU-type constraint
because PACE silently appends `gpu-v100`. `check.sh` passed cold with no manual fixes.
The original, unverified instructions follow for the record.

```bash
# --- where: scratch, not home. Home quotas are small and the checkout + traces is ~1.7 GB.
cd ~/scratch 2>/dev/null || cd "$SCRATCH" 2>/dev/null || { echo "find scratch: pace-quota / pace-whoami"; }

# --- clone WITH submodules (five of them; Uni-Lab-OS alone is 177 MB)
git clone --recurse-submodules git@github.com:daxdelvira/edgekv.git
cd edgekv

# --- python. bootstrap.sh uses uv if present, else venv+pip. Load a module first.
module avail python 2>&1 | head            # pick a 3.11+ 
module load python/3.11                    # ADJUST to what's actually there
./scripts/bootstrap.sh
./scripts/check.sh                         # must print PASS

# --- data. verify_data.sh pins every artifact; fetch what's missing.
cd third_party/agentic-kv-cache && ./fetch_data.sh && cd ../..     # 1.1 GB
gh release download v0.0.2 --repo uw-syfi/TraceLab --dir data/tracelab  # 260 MB; needs gh auth, else curl the URLs in data/manifest.yaml
./scripts/verify_data.sh                   # expect: 0 mismatched, 0 missing, 0 unpinned
```

**`check.sh` passing on PACE is itself a deliverable** — it is the "teammate clones
it cold" acceptance test from `docs/07-github-setup.md`, done on a genuinely
different machine. If any step needed a manual fix, that is a scaffold bug: fix it,
commit it.

### Getting a GPU

```bash
sinfo -o "%P %G %D %t"                     # partitions, GPU types, node counts
salloc --gres=gpu:1 -t 02:00:00 ...        # interactive; ADJUST partition/account
```

Phoenix and ICE have different partition names and accounts. **Record what works in
`scripts/remote/pace.md`** (create it) — the next session should not rediscover it.
Prefer `salloc` for iteration and `sbatch` for the prefill sweep (embarrassingly
parallel, restartable, suits a queue).

### vLLM

Needed for tasks 1, 2 and 4. Install into the venv on a GPU node, not the login node
— the wheel resolves against the CUDA it finds.

```bash
module load cuda                           # ADJUST version
.venv/bin/pip install vllm                 # pin the version in pace.md once it works
.venv/bin/python -c "import vllm; print(vllm.__version__)"
```

Model: **Llama-3.1-8B-Instruct** (matches F-2's byte conversion). If the gated
HuggingFace download is a problem, `Qwen2.5-7B-Instruct` is the fallback and is
already in `literature_defaults.yaml` — but then re-derive F-2's byte table.

## 4. Task details

### Task 1 — `src/edgekv/calib/kv_bench.py`

Load the model in vLLM, read the engine's own KV block geometry (block size, bytes
per block, num layers, kv heads, head dim, dtype) rather than computing from config,
and emit `models.<name>.kv_bytes_per_token`. Compare to the config-derived 131,072.
If they differ, say by how much and why in the YAML comment — that factor propagates
into F-2.

### Task 2 — `src/edgekv/calib/prefill_bench.py`

For n in {1k, 2k, 4k, 8k, 16k, 32k, 64k, 128k, 200k} tokens: prompt of that length,
measure time to first token with prefix caching **off** (we want pure prefill cost),
several repetitions, report the median. Fit `t = a·nᵇ` in log-log; **keep the raw
points in the YAML** next to `a` and `b` so a reader can check the power law actually
holds over the range rather than trusting the fit. `recompute_time()` in
`src/edgekv/sim/cost.py` consumes exactly this shape.

### Task 3 — `src/edgekv/calib/hbm_bench.py`

`torch.cuda` copy of a large tensor HBM→DRAM and back, pinned and pageable, best of
N. Report bytes/s for `server_hbm ↔ server_dram`. Mirror the shape of
`edgekv.calib.mem_bench` so the YAML slots in.

### Task 4 — the APC validation gate

This is the one to read `experiments/E1-calibration/README.md` for. Use
`third_party/TraceLab/replay/` (`session_runner`, Rust — `cargo build` on PACE) to
replay a TraceLab slice against vLLM with `--enable-prefix-caching`. Get vLLM's
reported prefix hit rate. Run the same slice through our simulator. Compare.

The simulator side does not exist yet as a runnable — `src/edgekv/sim/engine.py` and
`radix.py` are stubs — so **this task is gated on the laptop side finishing the tier
model.** Do tasks 1–3 first; by then the engine may exist. If not, stop at "vLLM
measured hit rate on slice X = Y%" and record it: that number is useful on its own.

## 5. Recording results

Every task:

1. Benchmark under `src/edgekv/calib/`, emitting YAML. **Run it locally on a login
   node once before booking a GPU** — two of the laptop's benchmarks failed on
   environment assumptions that only surfaced on contact with the machine
   (`/usr/bin/time` missing; `/tmp` being tmpfs).
2. YAML into `calibration/pace_gpu.yaml`. Delete the corresponding block from
   `literature_defaults.yaml` — a stale duplicate is worse than a missing one.
3. Entry in `docs/04-experiment-log.md` (format at the top of that file): machine,
   GPU type, module versions, vLLM version, the number, and anything surprising.
4. Commit per task, push. Attribution lines are in `CLAUDE.md`.

## 6. Things the laptop session would tell you over coffee

- The biggest schedule risk in Phase I is reimplementing TokenCake and CacheScout
  from prose. Outreach asking for code/config went out (`outreach/`); if a reply
  lands with either, it changes week 3 entirely.
- `lab_mixed` in F-3 is anomalously *good* (75% hit rate vs 45–55% for the single
  regimes) and unexplained. The lead: it is the only regime where concurrency
  matching moved the number much. Untested. Don't build on it.
- The 200 s spike in the AgentX gap histogram (~1,000 gaps at 10^2.3 s) is
  unexplained and looks like a timeout artifact. Nobody has looked.
- Upstream's SLICE[HCG] policy costs 40× LRU's runtime to be 81% worse. The
  elaborate policies move the most data. Over a slow link that should get worse,
  and `bytes over link` is the metric that will show it — it does not exist in the
  server-only literature. Lead with it when E2 runs.


---

## 7. PACE session, 2026-09-16 → 17 — what happened

Everything below ran on the `embers` queue; dax's own jobs were not touched.

**Done and pushed**
- `check.sh` PASS on a cold PACE clone; data verified `0/0/0`. The cold-clone
  acceptance test is passed on a second machine, with no scaffold fixes needed.
- **Task 1 — KV bytes/token: 57,344 B for Qwen2.5-7B**, engine == config exactly
  (ratio 1.0000, capacity cross-check identical). No padding/quantisation factor exists
  in vLLM 0.29 for a plain-GQA bf16 model, so Llama's 131,072 is very likely exact too,
  but unmeasured (gated).
- **Task 3 — HBM↔DRAM on the L40S: 27.0 / 26.4 GB/s pinned**, 10.8 / 13.8 pageable.
- **Task 2 — prefill on the L40S:** 1k→200k tokens, 0.076 s → 61.2 s. **The power law
  `cost.recompute_time()` consumes is the wrong shape**: residuals −25% (1k), +24%
  (32k), −26% (200k). Linear+quadratic (`prefill.server_gpu.fit_quadratic`) is within
  4% everywhere — 13,970 tok/s until attention takes over at ~63k tokens. Both fits
  and the raw points are in the YAML. **Decision for dax:** switch `recompute_time()`
  to the quadratic. It matters for H1 because the power law under-charges exactly the
  long-context recomputes the edge regime produces.
- The three replaced blocks are deleted from `literature_defaults.yaml`.
- **Task 4 — APC gate, tooling:** `apc_slice.py` (16-session TraceLab slice, committed),
  `apc_sim.py` (model of vLLM V1's prefix cache, unit-tested), `apc_gate.sbatch`
  (vllm serve + session_runner, one request in flight, three KV capacities),
  `apc_gate_sim.sh`. Results in §7a below as they landed.

**7a. APC gate results — PASS on every run.** Fixture: **303/303 rounds exact, Δ 0.000**.
Slice, one session in flight, 22 / 8 / 6.5 GiB: **365/373 exact, Δ −0.002 pt** each,
and byte-identical to each other (capacity never bound with one session). Slice,
**four sessions in flight, 8 GiB: vLLM's hit rate collapses 92% → 17%, TTFT p50 0.4 s
→ 21 s; the model follows it to Δ −0.03 pt, 260/373 exact** once it computes each
hit at the request's admission time (the runner's first-token timestamp) rather than
at arrival. Two vLLM rules had to be learnt from the server (final sampled token is
never cached; admission waits on the chunked-prefill budget); both are in `apc_sim`.
At 6.5 GiB with four
sessions: **16.31% vs 16.31%, Δ +0.004 pt, 340/373 exact.** Table and analysis in
`experiments/E1-calibration/result.md` §5.4.

**Left for the next session / dax**
- Decide the prefill cost-model shape (above). Three-line change in `cost.py`.
- Re-derive F-2's byte table for Qwen (or get an HF token and run
  `MODEL=meta-llama/Llama-3.1-8B-Instruct sbatch scripts/remote/pace/calib_gpu.sbatch`).
- A100/H100 repeats of tasks 2–3 are one `sbatch --partition=gpu-h100` away; the L40S
  numbers stand on their own but are not the "A100 minus weights" device F-2 talks about.
- When `edgekv.sim.engine` exists, replay `results/raw/pace/apc/*/rounds.jsonl` through
  it in `server_only` and expect `apc_sim`'s per-round numbers. That is the regression
  test that carries the gate forward.
