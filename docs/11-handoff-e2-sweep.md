# Handoff — run the E2 tier sweep on PACE

**Written 2026-09-30 by the laptop session. Executed the same day by the PACE session —
see `results/e2/README.md` and the 2026-09-30 E2 entry in `docs/04-experiment-log.md`.
Two corrections from contact: per-cell costs on PACE cpu-small nodes are ~4x the figures
below (a seed is ~6 h on 23 workers), and embers preempts long jobs routinely, which the
runner cannot survive without a resume mode.** `docs/10-handoff.md` is the general
state of play; `CLAUDE.md` is the durable context and the gotcha list. This file is
one job: run E2's cells and bring the results back.

---

## Why PACE for a CPU job

The sweep needs **no GPU**. It is pure discrete-event simulation over a pickled trace.
PACE is the right place anyway, for parallelism: the grid is embarrassingly parallel
across cells, and measured per-cell costs at 40 sessions are ~7 s (`lru_drop`),
~57 s (`lru_demote`), ~15 s (`belady`).

| where | cores | full 540-cell grid @40 sessions |
|---|---|---|
| laptop | 8 | ~45 min |
| ICE login node | 64 | ~5 min |
| Phoenix login node | 192 | ~2 min |

At 120 sessions multiply by ~3. So the laptop *can* do it, but PACE lets you sweep the
120-session grid and several seeds in the time the laptop does one pass — and F-2
showed the miss-ratio knee moves with session count, so multiple session counts is
not a luxury.

**Use a compute node via `salloc`, not the login node**, for anything beyond a smoke
test. Phoenix's login node was at load 77 on 192 cores when we measured the link;
taking 180 workers there would be antisocial and would also give noisy `wall_s`.

## What is already true

- `sim/{cost,radix,engine}.py` and policies `lru_drop` / `lru_demote` / `belady` are
  built and pushed. 46 tests pass.
- **The bridge is exact:** LRU-leaf in `server_only` reproduces F-2's miss-ratio curve
  on hit rate *and* eviction count at 8k / 20k / 50k blocks. Re-verified after two
  later changes. `pytest -k reproduces_f2` is that test; it takes ~6 min and needs the
  AgentX pickle.
- The hypothesis is **frozen** (`docs/00-hypothesis.md`, 2026-09-29). Read its M1–M4
  table and the predictions before interpreting anything.

## Setup

```bash
cd ~/scratch/edgekv || { cd ~/scratch && git clone --recurse-submodules \
    git@github.com:daxdelvira/edgekv.git && cd edgekv; }
git pull --ff-only origin main            # need >= 505552f
./scripts/bootstrap.sh
./scripts/check.sh                        # must print PASS

# traces: the sweep needs agentx.pkl (~434 MB, derived from a 569 MB download)
cd third_party/agentic-kv-cache && ./fetch_data.sh && cd ../..
./scripts/verify_data.sh                  # expect 0 mismatched, 0 missing, 0 unpinned
```

`scripts/remote/pace.md` has the module/partition details a previous session verified.

## The job

```bash
# 0. smoke test on the login node -- 6 cells, under a minute
.venv/bin/python -m edgekv.analysis.tier_sweep --dry-run \
  --devices a100_80g --regimes coding --links campus_wan_phoenix --policies lru_drop

# 1. get a compute node
salloc -N1 -n 64 -t 02:00:00 ...          # ADJUST partition/account; see pace.md

# 2. the grid. --jobs = cores you actually hold, minus one
.venv/bin/python -m edgekv.analysis.tier_sweep \
  --out results/e2 --jobs 63 --sessions 40,120 --seed 0
```

Then repeat with `--seed 1` and `--seed 2`. **Multiple seeds matter more than a
finer grid**: session arrival times are synthesised from a seed
(`agentx_events`), so a single seed gives one arrival layout, and F-3 showed
concurrency moves results. Three seeds lets us report a spread instead of a point.

Output is one JSON row per cell in `results/e2/sweep_<sha>_seed<n>.jsonl`.

## Bring the results back — and mind the .gitignore

`results/raw/` is gitignored but `results/e2/` is **not**, so the JSONL rows commit
normally. They are small (one line per cell). Commit them:

```bash
git add results/e2/ && git commit -m "E2: sweep rows, seeds 0-2, 40+120 sessions" && git push
```

**Also please commit `results/raw/pace/apc/*/rounds.jsonl`** (or copy them under
`results/e2/apc_rounds/`). Those are the E1 gate's per-round server numbers and they
exist only on PACE. The laptop session cannot inherit the gate without them, and
inheriting it is how the new engine gets validated against real vLLM rather than only
against the upstream simulator. If they are large, say how large and we will decide
where they live.

## What NOT to do

- **Do not interpret the two smallest devices as a policy result.** At the measured
  57,344 B/token, 68.8% of AgentX requests do not fit in a Jetson Orin 8 GB's KV
  budget at all and 31.4% do not fit in an RTX 3090 — a single request exceeds the
  whole device. The simulator reports these as `blocked`. Those cells are a
  **feasibility** finding (`experiments/E2-tier-sweep/finding-01-infeasibility.md`),
  and per falsification criterion F4 they are not evidence for or against P1. Read P1
  off `jetson_agx_64g` and `a100_80g`.
- **Do not edit `docs/00-hypothesis.md`.** It is frozen and append-only.
- **Do not add policies.** TokenCake / CacheScout / CacheTTL reimplementations are
  gated on F-1 (the SOTA matrix) and on the control gate in `docs/02-sota-matrix.md`.
- **Do not draw the phase diagram yet.** Get the rows; the analysis is a separate step
  and I would rather we agree on what "loses to LRU" means in the write-up first.

## If something breaks

- `load_stack` raises on a missing tier by design, naming the `allow_uncalibrated`
  opt-in. If you hit that, the fix is to name the tier explicitly, never to invent a
  number.
- A cell that runs far longer than the estimates above is a signal, not a hang — the
  last one of those turned out to be a quadratic heap scan. Check `wall_s` in the rows.
- `pkill -f tier_sweep` **will kill your own shell** (its command line contains the
  pattern). Use PIDs. Same class as the `pgrep -f` deadlock in `CLAUDE.md`.

## What comes back to the laptop

The JSONL rows, and the APC round logs. Then: phase-diagram analysis, gap-to-Belady
for P4, and the P5 test (does `lru_drop` beat `lru_demote` in the edge topologies, as
M1's 40× fetch-vs-recompute gap implies).
