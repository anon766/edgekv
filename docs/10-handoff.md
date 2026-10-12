# Handoff — state of play and next actions

**Updated 2026-10-12 by the autonomous PACE session (branch `e2-analysis-cost-model`,
not pushed).** Read `docs/12-problem-statement.md` for the TA-facing synthesis and
`docs/13-progress-2026-10-11.md` for what that session did, in order, with job IDs.
The 2026-09-17 text is kept below under "Previous handoff" because its history matters.

## 0. What changed on 2026-10-11/12 — read this first

1. **The E2 grid has been analysed** (`experiments/E2-tier-sweep/result.md`,
   `figures/`). Baseline, oracle headroom (P4, directional, feasible devices only),
   infeasibility, and the offload-vs-drop inversion (P5) are written up with the
   all-seeds rule. **P1 remains untested** — no named policy exists.
2. **The cost model had three defects, all favouring offload** (link 8× too cheap;
   write-back free and the link uncapacitated; chain ping-pong on promotion). Fixed as
   "v2" in `src/edgekv/sim/`; `--cost-model legacy` reproduces the committed rows to
   1e-9 (pinned test). **Do not cite v1 demote numbers**; cite v2 (`results/e2b/`).
3. **Three mechanism proxies exist** (`sim/policies/edge_aware.py`): demote-local,
   cost-aware, stall-offload (fixed-T, and amortised with oracle JIT prefetch). They
   are *not* TokenCake/CacheTTL; the control gate still applies to any such claim.
4. **E2b** (v2 rerun + sensitivities) ran on `embers`. Rows: `results/e2b/`. Analysis:
   `python -m edgekv.analysis.e2_report --rows results/e2b --out experiments/E2-tier-sweep/figures --tag v2 --cost-model v2`.
   If any job was preempted, resubmit the same `sbatch` line from
   `docs/13-progress-2026-10-11.md`; the runner resumes (append + skip existing cells).
5. **Branch state:** everything is committed on `e2-analysis-cost-model`. Merge or PR
   it to `main` (dax). Pushed to `origin` on 2026-10-12; no PR opened yet.

## 0a. Next actions, in order (also §6 of `docs/12-problem-statement.md`)

1. Read `docs/12-problem-statement.md` (complete) and `experiments/E2-tier-sweep/result.md`
   §5b–§7; decide what goes on the TA slides. All E2b cells landed (3,120 default + 
   sensitivities, verified); hypothesis "Result entry 1" is appended.
2. Rebuild CacheTTL behind the ABC and pass its control gate (owed since 7 Oct).
3. F-1 SOTA matrix (dax) — attribution of the mechanism failures to A1/A2 by paper.
4. Request rate as an explicit axis (`--arrival-window` sweep at fixed regime).
5. Jetson prefill calibration; campus off-VPN link re-measure; E4 spot check
   (LRU-leaf vs demote-local vs demote at 75 Mb/s on real vLLM+LMCache).

---

# Previous handoff (2026-09-16/17), retained

---

## 1. Status — the hypothesis is FROZEN

`docs/00-hypothesis.md` was frozen **2026-09-29**, deliberately without numeric
thresholds on P1/P4. Read its "Already established by measurement" table (M1–M4) and
"What freezing without numbers costs" before adding any result. The file is
append-only now.

| track | state |
|---|---|
| E0 replication | done — exact reproduction |
| F-2 capacity axis | done |
| F-3 tool-duration axis | done, with threshold sensitivity sweep |
| F-4 link axis | done — Phoenix + ICE measured over VPN |
| E1 calibration (all 4 tasks + APC gate) | **done** — gate matches vLLM to 0.03 pt |
| E3 `labgen` | **first build done** (malhar) — LLM-driven agent, real device contention, HIL gate, schema-conformant traces |
| **F-1 SOTA matrix** | **still owed** — no longer blocks the freeze, but blocks *attributing* failures to A1/A2/A3 |
| `sim/{cost,radix,engine}.py` + lru_drop / lru_demote / belady | **built**, bridge exact against F-2 at three capacities |
| E2 tier sweep | **grid run, 3 seeds, 1,080 cells each, committed** — `results/e2/`, log entry 2026-09-30; analysis is the next step |
| E2 interim finding | 68.8% of requests do not fit a Jetson Orin 8 GB at all — `experiments/E2-tier-sweep/finding-01-infeasibility.md` |

### The four measured results worth knowing by heart

- **M1.** Moving a median agent context over the measured link: **9.1 min**.
  Prefilling it: **15.2 s**. At p90, 20.9 min vs 61.7 s — a **40× gap**. This is A1
  failing, both sides measured.
- **M2.** Share of recompute past a 5-minute TTL: **9.0% → 64.7–92.6%** by changing
  tool-call duration alone, with no network model. Robust to ≤5.4 pt across a
  five-point threshold sweep.
- **M3.** LRU knee ~30,000 blocks; Jetson Orin 8 GB ≈22% hit, RTX 3090 ≈35%, A100
  ≈77%. Every capacity must name its model — geometry varies 2.3× across 7–8B models.
- **M4.** Simulator matches vLLM's prefix cache to **0.002 pt** uncontended, **0.03
  pt** with four sessions in flight. This is what makes directional predictions
  testable: **anything above ~0.1 pt is real signal.**

## 1a. Open handoff

`docs/11-handoff-e2-sweep.md` — **done 2026-09-30**: rows in `results/e2/`, gate logs in
`results/e2/apc_rounds/`. Read `results/e2/README.md` before analysing (seed spread, one
thing to check in the cost model, and how preemption shaped the files).

## 2. What to do next — in priority order

### Priority 1 — run the E2 grid  ✅ simulator done, grid outstanding

The simulator is built and bridge-verified. What remains is running the cells and
analysing them: `docs/11-handoff-e2-sweep.md`.

Order, and why:

1. **`cost.load_stack()`** — still `NotImplementedError`. Small: build a `TierStack`
   from `calibration/*.yaml` + a named `link_profiles.yaml` profile, carrying the
   calibration file and its SHA into the stack. Everything downstream needs it, and
   the calibration files are now all measured and type-clean.
2. **`radix.py`** — port from `third_party/agentic-kv-cache/src/replay.py`, keeping
   its three correctness properties (prefix-contiguous hits; a block with resident
   children is unevictable; the in-flight chain is pinned). Change: capacity in
   **bytes per tier**, and each node carries its current tier.
3. **`engine.py`** — port from `.../src/sim.py`, adding wall-clock time,
   tool-call stalls as first-class events (upstream's `api` field only advances a
   counter; TokenCake's whole mechanism lives inside the stall), and link accounting.

**Inherit the E1 gate as you go.** `results/raw/pace/apc/*/rounds.jsonl` holds
per-round server numbers. Replaying those in `server_only` and matching `apc_sim`'s
per-round output is a far stronger test than any unit test — and the `_c4` logs
(four sessions in flight) are where the scheduler actually gets exercised.

### Priority 2 — F-1, the SOTA matrix (dax, reading)

Not a freeze blocker any more, but **an attribution blocker**: without it, a failure
we observe in E2 cannot be pinned on A1, A2 or A3 with confidence. Three papers:
TokenCake (2510.18586), CacheScout (2608.14624), CacheTTL (2511.02230). Fill the three
"assumed" columns in `docs/02-sota-matrix.md` from each paper's *evaluation setup*
section, not its abstract.

Also still worth chasing: CacheScout's paper says it "will be open-sourced along with
the benchmark suite." If that has landed it replaces a from-prose reimplementation with
a reference implementation — check before starting the reimplementation work.

### Priority 3 — validate `labgen` against its own acceptance criterion (malhar)

`docs/03-workloads.md` requires the generator's **structural** statistics to fall
within tolerance of TraceLab's measured distributions before any result built on it is
reported: branching factor, context growth per round, output/input ratio, tool-call
arity, prefix-reuse depth. The TraceLab DuckDB is downloaded and pinned
(`data/tracelab/`), so this is a query away — `edgekv.calib.tool_latency` is a worked
example of reading it.

Malhar's own log entry already flags this as not done. It matters because the
E3 trace's value is that it is *structurally real and only temporally shifted*; without
the check it is a hand-written synthetic, which we said we would not rely on.

Two other things from that entry worth acting on: the Safety Checker's FLAG is logged
but does not block execution, and the Planner cannot yet choose between branching
paths — the second matters more for us, since branching is one of the structural
statistics above.

### Priority 4 — cheap, worth doing when convenient

- **Re-measure the link from campus, off-VPN.** The measured numbers are over
  GlobalProtect; if the tunnel is the constraint then the real path is faster and our
  numbers are **pessimistic — which flatters the hypothesis.** Ten minutes on campus.
- **Measure Llama-3.1-8B's KV geometry** (needs an HF token) to replace the
  config-derived 131,072 in F-2's byte table.
- **A100/H100 repeats** of the prefill and HBM benchmarks: `sbatch
  --partition=gpu-h100`. The current fits are L40S-only.
- **The unexplained 200 s spike** in the AgentX gap histogram (~1,000 gaps at
  10^2.3 s) still has nobody looking at it. Possibly a timeout artifact.
- **`lab_mixed`** remains anomalously *good* in F-3 (75% vs 45–55%) and unexplained.
  The lead is that it is the only regime where concurrency matching moved the number.

## 3. Rules that bite most often

All of `CLAUDE.md` applies. The three that have actually caught us:

1. **Every result file records its own parameters.** A run filed as "measured 188.4 s"
   was actually the 50 s run; only the sensitivity sweep caught it. Check the JSON's
   recorded parameters against the claim before citing.
2. **Loading a YAML is not validating it.** 28 values across three calibration files
   were silently strings because YAML 1.1 needs a signed exponent. Two tests now
   assert types; add more of that kind.
3. **`pgrep -f <pattern>` matches the shell running it.** A waiter written
   `until ! pgrep -f foo` never exits. Cost us a two-hour sweep that never started.

## 4. History

The PACE-specific setup instructions this file used to carry now live in
`scripts/remote/pace.md`, written by the session that actually verified them.
