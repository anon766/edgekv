# Experiment log

**Append-only.** Newest at the bottom. Record failed, abandoned, and
hypothesis-contradicting runs too — those are the most valuable lines in this file.

Format:

```
## YYYY-MM-DD — <who> — <experiment id> — <one-line outcome>
config:       experiments/<dir>/config.yaml
git_sha:      <parent repo sha>
calibration:  calibration/<file>.yaml  (sha: <sha>)
ran on:       <machine>
result:       <what happened, including numbers>
verdict:      PASS / FAIL / INCONCLUSIVE — <against which prediction in 00-hypothesis.md>
notes:        <surprises, doubts, what you'd do differently>
```

---

## 2026-09-14 — dax — E-none — repository scaffolded

No experiment yet. Tree created, docs stubbed, submodules pending.
Next: E0 replication of `agentic-kv-cache` on this laptop (CPU-only, no blockers).

## 2026-09-14 — dax — E0-replication — REPRODUCES EXACTLY (all 4 files)

```
config:       experiments/E0-replication/config.yaml
git_sha:      846be02
upstream_sha: 73e7e46807d007726e69c636deb2792439850757
calibration:  none (upstream accounts tokens, not wall-clock)
ran on:       daxarch — Intel TigerLake-LP, 8 cores, 15 GB RAM, no CUDA
```

**result:** All four result files identical to upstream's committed `results/` once
the wall-clock `sec` column is excluded — verified mechanically, not by eye. Every
`hit%`, `eff cost Gtok` and `vs LRU` figure matches to printed precision. Our `sec`
values run 1.5–2.7x upstream's (this CPU). Trace SHA256s pinned in
`data/manifest.yaml` and verified. Our outputs archived in
`experiments/E0-replication/ours/`.

Ablation headline: **nothing beats LRU-leaf at any of 8k/20k/50k blocks.** Best
alternative is SLICE[H] at -1.0%; adding mechanism (H -> HC -> HCG) is monotonically
worse. TTL-300s is identical to LRU-leaf in every cell.

**verdict:** PASS — simulator trusted, proceed to W2 tier extension. Baseline for
everything downstream is LRU-leaf (93.92% hit at 20k blocks), not a strawman.

**notes:** Three numbers worth carrying forward, all upstream's own:
- Duty cycle p50 = 13.9%; 85.5% of sessions execute <50% of their lifetime. Sessions
  are *already* mostly idle in the server regime — support for A2 from the data.
- Input p50 88.7k tok vs output p50 376 tok (236:1). Prefill dominates; the
  superlinear `recompute_time()` is load-bearing, not a nicety.
- Only 1.0% of gaps exceed 1h, and gaps >1h are just 5.8% of recompute while gaps
  <10s are 33.1%. **This is the direct challenge to P2** and E2 must move it.

Surprise: radix-leaf and flat LRU differ by <=0.0005 on all three Mooncake traces.
The radix structure earns its keep on AgentX, not universally — don't assume it
carries to a new trace without checking.

Two more for E2's design:
- LRU is at 95.76% by 50k blocks, and SLICE[H]'s deficit shrinks from -4.5% (20k) to
  -1.0% (50k) purely because the cache stopped being contended. **Pick sweep
  capacities from the measured working set**, or most cells will show "no difference"
  for reasons unrelated to the edge.
- SLICE[HCG] costs 255s vs LRU's 6s upstream (40x) to be 81% worse at 8k. The
  elaborate policies are the ones that move the most data, so an edge-server link
  should punish them further — `bytes over link` is the metric that shows it.

## 2026-09-14 — dax — E1-calibration (partial, edge_cpu only) — MEASURED

```
tool:         edgekv.calib.mem_bench, edgekv.calib.nvme_bench
output:       calibration/thinkpad_cpu_edge.yaml
ran on:       daxarch (a genuine edge_cpu node — real data, not a stand-in)
```

**result:**

| constant | measured | literature default | error |
|---|---|---|---|
| edge_dram read | 19.0 GB/s | 10 GB/s | 1.9× pessimistic |
| edge_nvme sequential read | 1.35 GB/s | 2.0 GB/s | 1.5× optimistic |
| edge_nvme 4K-random read | **63 MB/s** | *(no default)* | 20× below sequential |
| edge_nvme 4K-random latency | 65 µs/op | — | — |

**verdict:** PASS for the `edge_cpu` DRAM/NVMe tiers. GPU tiers still pending (P2).

**notes:** The 4K-random figure is the important one and we had no default for it at
all. A radix cache reads scattered prefixes, not one sequential sweep, so an NVMe
offload policy evaluated at 1.35 GB/s would look good in simulation and fail in E4.
`tiers.Tier` exposes a single `read_bw`; W2 must decide whether `cost.py` picks
sequential vs. random by run length, and document the choice.

**FAILED RUN, recorded deliberately:** the first `nvme_bench` invocation targeted the
session scratchpad under `/tmp`, which is **tmpfs**. It reported 4.3 GB/s 4K-random
at 0.9 µs/op — DRAM speed under an NVMe label, with `o_direct: true` and no error.
Plausible-looking and wrong. `nvme_bench` now refuses tmpfs/ramfs unless
`--allow-ram-fs` is passed, and records `fstype` and `device_backed` in its output.
Worth internalizing: nothing about that first result looked wrong.

## 2026-09-14 — dax — F-2 working set — MEASURED; knee at ~30k blocks (120 sessions)

```
config:  experiments/F2-working-set/  (mrc.txt, mrc.json)
ran on:  daxarch, LRU-leaf only, policy-independent, pre-freeze (permitted)
```

**result:** Footprint 1,036,657 distinct blocks (66.3M tok). MRC near-linear in
log-capacity at +12-15 pt/doubling from 1k to 30k blocks; knee at ~30k
(30k->50k = +6.87, 50k->80k = +3.07).

**verdict:** PASS. E2's capacity axis belongs in 1k-30k blocks at this session count.

**notes:** The byte conversion is the finding. At 128 KB/token for Llama-3.1-8B,
8,000 blocks = 67 GB. A100 (80 GB - weights) ~= 7,600 blocks ~= 60% hit; Jetson Orin
8 GB ~= 500 blocks ~= <20%. **Every realistic device sits in the steep region** --
the contended regime is not a modelling choice, it is where edge hardware lives.
State the axis in real device capacities, not round numbers.

Caveat with teeth: at 40 sessions the knee was ~20k; at 120 it is ~30k. "Contended"
is a RATIO. An edge node has fewer concurrent sessions but far less memory, and which
dominates is an E2 question. Session count must therefore be an E2 axis, not a fixed
convenience -- the capacity axis is specified as (capacity, n_sessions) pairs.

## 2026-09-14 — dax — F-3 retimed gaps — P2 mass-movement SUPPORTED; two confounds found

```
config:  experiments/F3-retimed-gaps/  (gaps_cap20000.txt/.json), cap 20000, seed 0
ran on:  daxarch, LRU-leaf only, policy-independent, pre-freeze (permitted)
control: `coding` row reproduces upstream's published table exactly at cap 40000
```

**result:** Recompute mass moves completely out of the short buckets.
`<10s` goes 51.8% -> 0.0% in every lab regime. Past a 5-minute TTL: 9.6% (coding) ->
62.5% (lab_mid), 92.8% (lab_slow), 56.9% (lab_mixed).

**The quotable one:** upstream showed a 5-min TTL NEVER fires under capacity pressure
(byte-identical to LRU). At lab timescales that same TTL governs 62-93% of all
recompute. CacheTTL's core mechanism goes from provably irrelevant to dominant purely
by moving the tool-call timescale.

**verdict:** P2 mass-movement SUPPORTED -- F2 does not apply, this is not a
bandwidth-only story. P2 as a HIT-RATE claim: NOT established.

**notes / two problems found, both cheap to fix now and expensive later:**

1. Hit rate is NON-MONOTONIC in gap length: lab_fast (30s-2min) is worst at 32.7%,
   lab_slow (20min-4h) better at 43.2%. Concurrency does not explain it -- corrected
   request-weighted concurrency moves only 35->51 and is anti-correlated with hit
   rate. Leading explanation is interfering requests per gap (gap x request_rate),
   which is near-monotonic across regimes (coding 0.07, lab_mixed 2.87, lab_slow
   4.61, lab_fast 6.52, lab_mid 8.88) but inverts for lab_fast/lab_mid, so it is not
   the whole story.

2. **The request rate is an artifact of our design, not physics.** We hold request
   COUNT fixed and stretch wall-clock, so req/h falls mechanically as gaps grow
   (391/h lab_fast -> 4.6/h lab_slow). A real lab's request rate is set by its
   instruments. Any F-5 threshold stated over "tool-call duration" would therefore be
   partly a prediction about our own trace construction. MUST be resolved before
   F-5: make request rate an explicit E2 axis and report both.

3. Human pauses are currently retimed as if they were tool calls (a 5.7-day human
   gap becomes 30-120s under lab_fast). This erases the idle structure A2 is about
   and is the likely cause of lab_fast's anomaly. CacheWise's
   tool_duration_prediction/insert_human_pauses.py exists for exactly this reason --
   read it, then classify gaps as tool vs human and retime only the tool ones.

**METRIC DEFECT, found and fixed in the same session:** session_stats() originally
reported `mean_live_sessions` averaged over wall-clock, which gave 6.0 for lab_slow
while peak was 120 -- the mean was dominated by a 3819-hour tail with one straggler
session alive alone. Replaced by request-weighted concurrency (live@req p50/p90),
which is what the cache actually experiences. The broken field is retained and
labelled rather than deleted, so the defect stays visible.

## 2026-09-14 — dax — F-3 fixes + tool-latency calibration — CONFOUNDS REMOVED

```
config:  experiments/F3-retimed-gaps/gaps_fixed.{txt,json}
         human-pause threshold 50s (guess), concurrency matched live@req p50 = 42
ran on:  daxarch. Policy-independent (LRU only), pre-freeze, permitted.
control: coding regime still reproduces upstream's published table exactly at cap 40000
```

**result:** both F-3 confounds removed. Hit rate before -> after:

| regime | before | after |
|---|---|---|
| coding | 80.13% | 79.19% |
| lab_fast | 32.72% | **54.45%** (+21.7 pt) |
| lab_mid | 40.62% | 49.50% |
| lab_slow | 43.18% | 48.68% |
| lab_mixed | 69.88% | 75.88% |

**verdict:** the lab_fast anomaly was largely an artifact of the two confounds. With
them removed, lab_fast > lab_mid > lab_slow decreases monotonically in gap length,
which it did not before. P2's mass-movement result is unchanged and survives both
fixes (`<10s` 53% -> 0%; past a 5-min TTL 9% -> 61-92%).

**notes:**
- lab_mixed is still out of order -- better than its mean gap length implies. Not
  explained; do not claim it is.
- RESIDUAL LIMITATION: concurrency matching controls how many sessions are LIVE, not
  how many are actively issuing requests. A session inside a 4-hour gap is live but
  not competing for cache, so request rate is still not fully controlled. This may be
  part of why lab_mixed is anomalous.

## 2026-09-14 — dax — E1 (partial): tool-latency calibration — MEASURED

```
tool:   edgekv.calib.tool_latency
input:  TraceLab v0.0.2 syfi_coding_trace.duckdb (CC BY 4.0), sha pinned in manifest
output: calibration/tool_latency.yaml
```

**result:** per-ROUND total tool time across 566,623 rounds / 734,105 tool calls
(mean 1.30 calls per round): p50 0.30s · p90 15s · p95 30s · **p99 188.4s** ·
p99.9 1299s · max 440,698s (5.1 days).

**verdict:** the human-pause threshold is now measured rather than guessed. Set to
the p99 of per-round tool time = **188.4s**, at which only 1.0% of real tool rounds
are misclassified as human pauses while ~5.8% of AgentX gaps exceed it -- so a gap
that long is several times more likely to be a person than an instrument.

**notes:** the earlier default of 50s came from reading the AgentX gap histogram,
which is not cleanly bimodal; it was a guess wearing a measurement's clothes, and it
would have misclassified 3.9% of real tool rounds. Per-ROUND rather than per-call
matters: a gap between LLM requests spans every tool call in the round, so per-call
latency would set the threshold too low.

Incidental: TraceLab v0.0.2 is **larger than the paper describes** -- 665,453 rounds
and 743,819 tool calls against the paper's 357,161 / 432,510. The dataset has grown
since publication. Cite the release tag, not the paper's counts.

## 2026-09-14 — dax — F-3 MISLABELLING, caught by the sensitivity sweep

**what happened:** the figures filed as "v3, measured threshold 188.4s" were actually
run at the earlier **50s** guess. `gaps_fixed.json` records
`human_pause_threshold_s: 50.0`. The run predated the TraceLab calibration; the
default in the code changed afterwards, the result file did not.

**how it was caught:** the sweep's 50s row came back byte-identical to the numbers
filed as 188.4s, which is only possible if they were the same run. A single
configuration would not have exposed this.

**fixed:** files renamed `gaps_v2_thr50.*`, result.md relabelled with an explicit
correction notice, v3 pending. The fix-decomposition table is still valid but is
labelled as measured at the 50s threshold.

**lesson, worth keeping:** the result file records its own parameters -- that is what
made this diagnosable in one command. A figure whose provenance lives only in the
filename is not evidence. Check `--json-out` metadata against the claim before
citing, not after.

## 2026-09-14 — dax — F-3 threshold sensitivity sweep — COMPLETE; splits the result in two

```
config:  experiments/F3-retimed-gaps/threshold_sensitivity.txt
         5 thresholds (0/50/188.4/300/1299 s) x 5 regimes, cap 20000,
         concurrency matched live@req p50 = 42
v3:      gaps_v3_thr188.{txt,json}  (the genuine measured-threshold run)
```

**result — the TTL metric is robust:** % of recompute past a 5-minute TTL varies by
at most 5.4 points across the whole sweep. `lab_slow` moves 0.8 points; the coding
baseline is exactly 9.0% at every setting. The 9.0% -> 64.7-92.6% claim does not
depend on the human-pause split at all.

**result — hit rate is not:** two separate sensitivities.
- Whether the split exists dominates: for lab_fast, not splitting costs 21.8 points,
  while moving the threshold across four defensible choices (50-1299 s) costs 0.39.
  Good case -- depends on a modelling decision, not on a tuned number.
- lab_slow is the exception: 5.25 points across the four real thresholds, monotonically
  down as the threshold rises (higher threshold -> fewer gaps called human -> more
  stretched to 20min-4h, which is longer than most human pauses). lab_slow's hit rate
  is not citeable.

**THE IMPORTANT ONE — the residual confound is now quantified at ~21 points.**
The 1299 s row reclassifies only ~1% of gaps and should therefore behave like
DISABLED. For lab_slow it does (43.43 vs 43.62). For lab_fast it does NOT: 54.40 vs
32.96, a 21.4-point swing from 1% of gaps. Those are the multi-day human pauses;
compressing them collapses wall-clock, raising system-wide request rate and
interference per gap. Concurrency matching cannot absorb this because it equalises
LIVE sessions and a session inside a multi-day pause is live without competing.

**verdict:**
- TTL result: SAFE for F-5, magnitude and direction.
- Ordering lab_fast > lab_mid > lab_slow: SAFE **conditional on the split** -- it
  inverts at DISABLED, and holds at every real threshold.
- Hit-rate magnitudes: NOT USABLE. The residual confound (21 pt) exceeds the effects
  we would want to claim. Close it by making request rate an explicit E2 axis.

**also:** the sweep is what caught the v2/v3 mislabelling (see the previous entry).
Running one configuration would not have.

## 2026-09-14 — dax — F-4 blocked: PACE unreachable off-campus; link_bench.sh fixed

**result:** F-4 cannot run from a home network. Verified: `github.com:22` OPEN,
`login-ice.pace.gatech.edu:22` and `login-phoenix.pace.gatech.edu:22` both
BLOCKED, no VPN interface present. ICMP to PACE is blocked entirely (3/3 packets
lost), so `ping`-based RTT is useless there. GT VPN (GlobalProtect) required.

**two script bugs found before anyone wasted cluster time on them:**
1. `scripts/remote/link_bench.sh` depended on `/usr/bin/time`, which is **not
   installed on Arch by default**. The script would have died on its first timing
   call. Replaced with bash `date +%s%N`.
2. RTT was measured with `ping`. PACE blocks ICMP, so it would have silently fallen
   back to timing SSH handshakes -- which includes crypto negotiation and badly
   overestimates. Replaced with a TCP handshake to port 22 (~1 RTT, no extra tools).

Also added a preflight that fails fast with the VPN instructions instead of hanging,
and an `over_vpn` field in the emitted profile, since a tunnelled measurement includes
tunnel overhead and must not be cited as a bare network path.

**verdict:** BLOCKED on VPN, not on the script. Runbook in
`experiments/E1-calibration/README.md`.

**note:** neither bug would have appeared in review -- both needed the script to
actually be run. Worth remembering for the remote benchmarks P2 has yet to write.

## 2026-09-16 — claude (PACE session, for dax) — E1 tasks 1–3 — GPU constants measured on an L40S

```
config:       scripts/remote/pace/calib_gpu.sbatch (job 13275671; a first attempt, 13275576, died on a YAML
              serialisation bug before measuring anything and is recorded in results/raw/pace/slurm-13275576.out)
git_sha:      66b4edf (benchmarks) — calibration written at that sha, refit at the sha of this entry
calibration:  calibration/pace_gpu.yaml  (measured: true; sha in git)
ran on:       PACE Phoenix atl1-1-01-004-31-0, gpu-l40s, NVIDIA L40S 46 GB, driver 595.71, embers QOS
              vllm 0.29.0 / torch 2.13.0+cu130 / python 3.12.8; model Qwen/Qwen2.5-7B-Instruct (bf16)
```

**result:**
- *Task 1, KV bytes/token* (`edgekv.calib.kv_bench`): the engine reserves **57,344 B/token**
  for Qwen2.5-7B — identical to the config arithmetic `2·28·4·128·2`, and the capacity
  cross-check (bytes set aside ÷ tokens the engine says fit) gives 57,344.2. No KV
  quantisation, no page padding; 16-token blocks of 917,504 B. **Not Llama-3.1-8B:** gated on
  HF, no token on this account. Llama's config-derived 131,072 is unverified but the mechanism
  that could have broken it (padding/quantisation) did not appear here, so it is likely exact
  too. F-2's byte table assumed 128 KB/token; for Qwen it is 2.29× smaller.
- *Task 3, HBM↔DRAM* (`edgekv.calib.hbm_bench`, 1 GiB, best of 7): **pinned H2D 27.0 GB/s,
  D2H 26.4 GB/s; pageable H2D 10.8, D2H 13.8 GB/s.** Flat from 64 MiB to 1 GiB. The
  literature default was 20 GB/s "PCIe 4 pinned"; the L40S is PCIe 4 x16 and pinned copies
  beat the guess, pageable copies are 2–2.5× slower than it. Pinned is what the tier uses.
- *Task 2, prefill* (`edgekv.calib.prefill_bench`, prefix caching off, 5 reps, median):

  | n | 1k | 2k | 4k | 8k | 16k | 32k | 64k | 128k | 200k |
  |---|---|---|---|---|---|---|---|---|---|
  | t (s) | 0.076 | 0.145 | 0.306 | 0.664 | 1.52 | 3.62 | 9.57 | 28.6 | 61.2 |
  | k tok/s | 13.5 | 14.1 | 13.4 | 12.3 | 10.8 | 9.0 | 6.8 | 4.6 | 3.3 |

  Power law as `cost.recompute_time()` wants it: **t = 9.28e-6 · n^1.259** (r² 0.993 in
  log-log). But the residuals are systematic, not noise: −25% at 1k, +24% at 16–32k, **−26% at
  200k**. A linear-plus-quadratic form **t = −4.4e-4 + 7.16e-5·n + 1.13e-9·n²** fits every
  point within **4%**: 13,970 tok/s in the linear regime, attention overtaking at ~63k tokens.
  The literature default (a=2.5e-6, b=1.15, "A100") predicts 1.9 s at 128k; the L40S measures
  28.6 s.

**verdict:** PASS for tasks 1 and 3 (numbers replace the guesses). Task 2 is measured but
**the cost model's shape is wrong for it**: a single power law under-charges 200k-token
recomputes by a quarter and over-charges 16–32k ones by a quarter, on the same GPU. Both fits
and the raw points are in the YAML (`prefill.server_gpu.fit_quadratic`); which one
`recompute_time()` consumes is dax's call (simulator owner). Recommendation: the quadratic.

**notes:**
- Three literature blocks deleted from `literature_defaults.yaml` (rule: no stale duplicates):
  `models.qwen2.5-7b`, `tiers.server_dram`, `prefill.server_gpu`. `llama-3.1-8b` stays.
- The prefill fits were re-derived on the login node from the raw points
  (`experiments/E1-calibration/prefill_raw_qwen2.5-7b_l40s.json`, `prefill_bench --refit`)
  after the GPU run, to add the quadratic; the raw points are the measurement, the fit is
  arithmetic. `meta.runs.prefill_bench.refit: true` records this.
- This is an L40S, not the A100/H100 the plan assumed — it is what embers handed out at
  23:36. The YAML names the GPU. A100/H100 runs are one `sbatch --partition=gpu-h100` away.
- 200k tokens needed YaRN (factor 6.26) past Qwen's 32k window; timing-valid, output-invalid.
- Chunked prefill was on at vLLM's default 8,192-token chunks; recorded in the YAML.

## 2026-09-17 — claude (PACE session, for dax) — E1 task 4 — APC gate: vLLM vs block-cache model, exact on the fixture, −0.002 pt under 91k evictions

```
config:       scripts/remote/pace/apc_gate.sbatch (jobs 13275594, 13276373), experiments/E1-calibration/apc_slice.csv
              (16 TraceLab sessions / 373 rounds, seed 0, meta in apc_slice.meta.json), TraceLab fixture
              third_party/TraceLab/replay/examples/multi_session_large.csv (48 sessions / 303 rounds)
git_sha:      557c475 (apc_sim with the final-token rule)
calibration:  none consumed — this measures the cache, not the cost model
ran on:       PACE Phoenix gpu-l40s (atl1-1-01-004-31-0 and -33-0), NVIDIA L40S 46 GB, embers QOS
              vllm 0.29.0 serve, --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
              --max-model-len 131072 (YaRN x4) --kv-cache-memory-bytes {22 GiB, 8 GiB, 4 GiB};
              session_runner (TraceLab 11b8b14, rustup stable) --max-active-sessions 1, text pool enwik9
```

**result:** per-round comparison of vLLM's reported `cached_tokens` against
`edgekv.calib.apc_sim` (a model of vLLM V1's prefix cache) on the same request log:

| run | KV tokens | rounds | planned | server | sim | Δ | exact rounds |
|---|---|---|---|---|---|---|---|
| fixture, 22 GiB | 421,088 | 303 | 81.66% | 81.47% | 81.47% | 0.000 pt | 303/303 |
| slice, 8 GiB | 149,792 | 373 | 93.06% | 92.35% | 92.35% | −0.002 pt | 365/373 |
| slice, 22 GiB | 421,088 | 373 | 93.06% | *running at time of entry — see the addendum below* | | | |
| slice, 4 GiB | ~74,900 | partial | 93.06% | *same* | | | |

The 8 GiB run evicted 91,511 blocks (model's count); all 8 disagreeing rounds are the
server hitting *past* `prefix_len` — the runner's fresh input equalled the previous
output because Qwen reproduces enwik9 at temperature 0 (previews show the XML dump
structure verbatim). Harness artefact, upper-bounds the server, worth 0.002 points.

**verdict:** PASS against the gate in `experiments/E1-calibration/README.md` ("within
~5 points"): the discrepancy is three orders of magnitude inside it and is explained
round by round. With the caveat that this validates a model of *vLLM's* cache, not
`edgekv.sim.engine` (still a stub): the tiered engine must reproduce
`results/raw/pace/apc/*/sim.json` in `server_only` before it inherits this result.

**notes:**
- Two rules were learnt from the server, not the docs: the final sampled token is
  never computed, so a request ending on a block boundary leaves that block unhashed
  (12/208 fixture rounds wrong until modelled, then 0/303); and a block-aligned prefix
  hits one block fewer than `prefix_len/16` when it *is* the whole prompt (the
  "compute at least one token" cap). Both are unit-tested.
- 24 s per round on the L40S (decode ~30 tok/s single-stream, prefill of misses) makes
  the 373-round slice a 2.5 h run — one capacity per 4 h job. The fixture takes 25 min.
- The first job's 32 GiB KV setting OOMed on the 46 GB L40S twice (fixture and slice)
  before the 8 GiB run; the script now sizes the no-pressure run to the GPU.
- Prometheus `prefix_cache_hits_total` agrees with Σ`cached_tokens` up to the runner's
  preflight probe (496 tokens), so either counter can be cited.
- TTFT on the 8 GiB run: p50 0.40 s, p90 1.5 s, max 16.7 s (a 90k-token recompute
  after the cache turned over) — the shape E2 is about, seen on real hardware.

## 2026-09-17 — claude (PACE session, for dax) — E1 task 4 addendum — all capacities, and four sessions in flight

```
config:       scripts/remote/pace/apc_gate.sbatch, jobs 13276373 (slice 22 GiB), 13278195 (slice 6.5 GiB, H100),
              13279242 (slice 8 GiB, 4 sessions, A100), 13280119 (slice 6.5 GiB, 4 sessions, A100)
git_sha:      16d0c12 (apc_sim with --concurrent)
ran on:       PACE Phoenix, L40S / H100 / A100 as noted, embers QOS
```

**result:**

| run | GPU | KV tokens | in flight | server | sim | Δ | exact |
|---|---|---|---|---|---|---|---|
| slice, 22 GiB | L40S | 421,088 | 1 | 92.35% | 92.35% | −0.002 pt | 365/373 |
| slice, 8 GiB | L40S | 149,792 | 1 | 92.35% | 92.35% | −0.002 pt | 365/373 |
| slice, 6.5 GiB, 114,688 window | H100 | 121,696 | 1 | 92.35% | 92.35% | −0.002 pt | 365/373 |
| **slice, 8 GiB, 4 sessions** | A100 | 149,792 | **4** | **16.82%** | **16.78%** | **−0.03 pt** | 260/373 |
| slice, 6.5 GiB, 4 sessions | A100 | 121,696 | 4 | *running — see the next entry* | | | |

- **Single session: capacity never bound.** 22, 8 and 6.5 GiB give byte-identical
  server totals (17,399,680 / 18,841,446). Each session's footprint fits, sessions
  share nothing, so LRU never evicts anything a later request wants. Those runs
  validate hashing and the hit rules, not eviction order. A 4 GiB run was refused
  (vLLM needs 7 GiB to hold one 131k request); 6.5 GiB with a 114,688 window is the
  floor for this slice.
- **Four sessions: hit rate 92% → 17%, TTFT p50 0.4 s → 20.8 s (p90 41 s, max 186 s).**
  This is the first measured thrash on this project's own workload shape, and it is at
  a concurrency of four. vLLM preempted 3 requests.
- The model needs the *admission time* to follow it: hits computed at arrival
  over-predict by 10 points; at the runner's first-token time the error is −0.03 points
  with 260/373 rounds exact. The server log explains why: requests queue for the
  chunked-prefill token budget ("Running 1, Waiting 3, KV usage 23%"), so a hit is
  evaluated well after arrival.

**verdict:** PASS on every run, now including eviction order under real contention.
The gate's "within ~5 points" is met by two orders of magnitude when the request
schedule is known. **What the tiered simulator inherits from this:** its cache can be
exact; its *scheduler* (admission timing, chunked prefill, preemption) is what will set
its error bar under concurrency, and E2 runs sessions concurrently.

**notes:**
- **Mislabelled-run near miss, recorded per rule 6.** Job 13279242's RUNS list still
  contained `slice_small_c4` after that run had been handed to job 13280119; when
  13279242 reached it, its `vllm serve` truncated the live run's `server.log` (the
  `GPU KV cache size` line is gone; the value is 121,696, identical to the sequential
  6.5 GiB run with the same settings). `rounds.jsonl`, `runner.stderr` and the
  metrics scrapes were not touched; 13279242 was cancelled within a minute. The
  script now writes `owner.job` and skips a directory whose owner is still running.
- The model preempts 56 times where vLLM preempted 3: a slightly-early admission
  runs it out of blocks vLLM had not yet allocated. Those are among the 106 inexact
  rounds; the aggregate is unaffected.
- Three GPU types served this gate (L40S, H100, A100); cache behaviour is identical
  across them, wall-clock is not (6.5 GiB single-session: 77 min on the L40S-class
  pace, 22 min on the H100).

## 2026-09-17 — claude (PACE session, for dax) — E1 task 4, last row — slice, 6.5 GiB, four sessions: 16.31% vs 16.31%

```
config:       scripts/remote/pace/apc_gate.sbatch RUNS=slice_small_c4 (job 13280119), git 19413b8
ran on:       PACE Phoenix atl1-1-01-002-28-0, gpu-a100, NVIDIA A100 80GB, embers
```

**result:** server 16.31% (3,072,576 / 18,841,446 cached prompt tokens), model 16.31%,
**Δ +0.004 pt, 340/373 rounds exact, 348 within a block.** vLLM preempted 1 request, the
model 3. TTFT p50 25.0 s, p90 52 s, max 231 s; 4.07 GPU-hours for the slice. Prometheus
`prefix_cache_hits_total` 3,073,072 vs Σ`cached_tokens` 3,072,576 (probe: 496).
`kv_cache_size_tokens` for this run's `run.json` is taken from the identical-settings
sequential run (121,696) because this run's `server.log` was truncated by job 13279242
(previous entry); the model's 340/373 agreement with that value is the confirmation.

**verdict:** PASS. Gate closed on all six runs. E1 is complete for Qwen2.5-7B.

## 2026-09-22 — dax — F-4 (Phoenix) — MEASURED; and a latent YAML bug found

```
tool:    scripts/remote/link_bench.sh (SSH_CONTROL multiplexed)
path:    daxarch (home wifi) -> GT GlobalProtect VPN -> login-phoenix.pace.gatech.edu
output:  calibration/link_profiles.yaml : campus_wan_phoenix
```

**result:**

| | |
|---|---|
| RTT | **14.449 ms** (median of 9 TCP handshakes; PACE blocks ICMP) |
| downstream (server -> edge) | **74.7 Mb/s** |
| upstream (edge -> server) | **121.2 Mb/s** |

**verdict:** PASS for Phoenix. ICE still pending (control socket not opened yet).

**the number that matters.** Downstream is the direction a KV *fetch* uses, and it is
the SLOWER one. At the measured 57,344 B/token (Qwen2.5-7B, `pace_gpu.yaml`):

| context | KV size | time to move over this link |
|---|---|---|
| 8,000 tok | 0.46 GB | 49 s |
| 32,000 tok | 1.84 GB | 3.3 min |
| **88,768 tok** (AgentX median input) | **5.09 GB** | **9.1 min** |
| 204,288 tok (AgentX p90) | 11.71 GB | 20.9 min |

Moving a median agent context across this link takes **nine minutes**. Prefill for the
same context is seconds (`pace_gpu.yaml: prefill`). That is assumption A1 failing by
two orders of magnitude, measured rather than argued -- and it is the strongest
quantitative support for the hypothesis we have so far. It also suggests the
interesting edge-server design question is not "when should we offload KV" but
"when is offloading ever worth it at all", which is a sharper question than E2
currently asks.

**caveats, all recorded in the profile:** over VPN (includes tunnel overhead);
cipher-limited SSH, so a LOWER bound; multiplexed over one ControlMaster connection,
so one stream's worth rather than aggregate. Re-measure on campus off-VPN before
treating the asymmetry as a property of the path rather than of the tunnel.

**unexpected:** downstream slower than upstream by 1.6x. Plausible over a tunnel, not
predicted. Flagged in the profile note.

## 2026-09-22 — dax — LATENT BUG in every calibration file — FIXED

**what:** YAML 1.1 requires a signed exponent. `1.0e9` parses as a **string**;
`1.0e+9` parses as a float. 28 values across `link_profiles.yaml`,
`literature_defaults.yaml` and `thinkpad_cpu_edge.yaml` were silently strings --
including **every placeholder link bandwidth**.

**how found:** printing the profile table after recording the Phoenix measurement.
The measured value (written `7.46615e+07` by the script) was a float; every
hand-written neighbour was not.

**impact if missed:** the first E2 run to do arithmetic on a link profile would have
raised a TypeError -- or worse, string-compared. Not caught by anything we had.

**fixed:** all 28 rewritten with signed exponents; two regression tests added
(`test_calibration_numerics_are_numbers_not_strings`,
`test_measured_link_profiles_have_provenance`).

**lesson:** loading a YAML is not validating it. Assert the *types* you expect.

## 2026-09-22 — dax — F-4 (ICE) — MEASURED. F-4 COMPLETE.

```
tool:   scripts/remote/link_bench.sh (SSH_CONTROL multiplexed)
path:   daxarch (home wifi) -> GT GlobalProtect VPN -> login-ice.pace.gatech.edu
output: calibration/link_profiles.yaml : campus_wan_ice
```

| link | RTT | down (server->edge) | up (edge->server) |
|---|---|---|---|
| Phoenix | 14.4 ms | 74.7 Mb/s | 121.2 Mb/s |
| ICE | 17.4 ms | 78.6 Mb/s | 143.7 Mb/s |

**verdict:** F-4 COMPLETE. Two independent measurements agreeing within 5% on
downstream, from different clusters and allocations.

**the asymmetry is real and its cause is now narrowed by measurement, not guessed.**
Downstream -- the direction a KV fetch uses -- is the slower one in both, reversing
the usual home-broadband pattern, so the home pipe is not the constraint.

I initially wrote that login-node CPU was the leading suspect (shared, busy, and the
sender in that direction). **Checking it refuted it:** at measurement time Phoenix was
at load 77.7 on 192 cores while ICE was at 5.5 on 64 -- 7x difference in contention --
yet downstream differed by 5%. Local AES-128-GCM benchmarks at 11.6 GB/s, roughly
1000x the observed rate, so local crypto is out too. That leaves the GlobalProtect
tunnel. Two minutes of checking turned a plausible-sounding guess into a ruled-out
one; it would otherwise have gone into the record as fact.

**still to do before E2 cites these:** re-measure from campus off-VPN. If the tunnel
is the constraint, the real campus path is faster and these are pessimistic -- which
matters, because a pessimistic link makes our hypothesis look better than it is.

## 2026-09-22 — dax — F-2 byte table re-derived at measured KV geometry; prefill law switched

**Two follow-ups from E1, both cheap, both changing a stated claim.**

### F-2 byte table — no re-run needed

The miss-ratio curve is stored in blocks and hit rates and is model-independent, so
only the byte column changed. Recomputed from the existing `mrc.json`; zero compute.
`working_set.py` now reads geometry from `calibration/*.yaml`, preferring entries
marked `measured`, instead of a constant in the source.

| device | Llama (131,072 B/tok, config) | Qwen (57,344, **measured**) |
|---|---|---|
| Jetson Orin 8 GB | 21% | 22% |
| RTX 3090 24 GB | 21% | 35% |
| Jetson AGX Orin 64 GB | 50% | 67% |
| A100/H100 80 GB | **60%** | **77%** |

**A claim of ours was wrong.** "Even a full A100 reaches only ~60%" is off by 17
points at the measured geometry — it reaches 77%. Corrected in F-2's result.md, its
README, E2's README, and the handoff.

**What survives, and is stronger:** small edge devices remain deep in the steep region
(Jetson 8 GB at 22%, 3090 at 35%), and the edge-to-server gap *widens* from 20%→60%
to 22%→77%. The effect the project is about is larger than we thought.

**New requirement for E2:** KV geometry varies 2.3x across comparable 7-8B models, so
every capacity must name its model. Two papers both reporting "80 GB of KV cache" may
describe working sets differing by more than twofold.

### Prefill: power law -> quadratic

E1 fitted both. Max absolute residual: power law **26.6%**, quadratic **4.0%**. The
power law's log-log r^2 is 0.9926, which looks excellent and is misleading -- r^2 in
log space tolerates large proportional error at the ends.

`cost.recompute_time()` now prefers `fit_quadratic` and falls back to the power law
only when no quadratic is calibrated. The quadratic is also the physically correct
shape (linear projections + quadratic attention), and its measured crossover at
n = 63,460 sits **below** AgentX's median input of 88,768 -- our workload is in the
attention-dominated regime, exactly where a whole-range power law is worst.

Divergence across our range:

| n tokens | quadratic | power law | error |
|---|---|---|---|
| 1,024 | 0.074 s | 0.057 s | −23% |
| 32,768 | 3.56 s | 4.49 s | +26% |
| 88,768 (median) | 15.24 s | 15.75 s | +3% |
| 204,288 (p90) | **61.69 s** | **44.98 s** | **−27%** |

Wrong in both directions. This is the price of "drop it and re-prefill", so a 26%
error is larger than several effects E2 intends to resolve.

Guarded: c0 is a small negative intercept, so the polynomial goes negative for tiny n
below the fitted range. Floored at the linear term -- a 1-token prefill is not free.

## 2026-09-26 — malhar — E3-lab-workload — first labgen build, characterization only

```
config:       experiments/E3-lab-workload/ (no config.yaml -- not a policy sweep, see README)
git_sha:      94ced50
calibration:  none (durations from traces/retime.py's literature-cited regimes, not a new calibration)
ran on:       local laptop, Qwen2.5-1.5B via llama-server (agent decisions only, not the timing model)
```

**result:** Built `src/edgekv/labgen/` (`devices.py`, `workflow.py`, `agent_runner.py`)
-- an LLM-driven Planner + Safety Checker that actually executes a protocol (a
Grignard-reaction workup) against simulated instruments with real `asyncio.Lock`
contention and a human-in-the-loop gate, and records the run as real
`Session`/`Request`/`ToolCall` trace data (schema.py-conformant). Ran 2 concurrent
sessions sharing one device pool; both genuinely contended for `heatchill`. Trace
saved to `experiments/E3-lab-workload/grignard_2session_trace.json`
(session-0: 7 rounds / 7,148.7s true protocol time; session-1: 7 rounds / 5,835.3s).
4 passing tests in `tests/test_labgen.py`.

**verdict:** INCONCLUSIVE by design -- this is workload-generator infrastructure,
not a policy comparison (P2-style predictions need `sim/engine.py`, still
unimplemented). What it does establish: real tool-call idle windows here (30s-4hrs)
dwarf recompute/fetch cost at every step except the human-sign-off gate's quick
path and multi-session contention -- so a future E2-style policy sweep on this
trace should target those two spots specifically, not the whole workflow, or risks
a false "prediction doesn't matter" conclusion driven by the workload, not the
policy.

**notes:** Not yet checked against docs/03-workloads.md's acceptance criterion
(structural stats vs. TraceLab) -- do that before citing any result built on this
trace. Safety Checker FLAG is logged but doesn't block execution yet (no
remediation path). Only one protocol implemented; the Planner orders independent
steps but doesn't yet choose between branching paths. UniLabOS's actual code was
read for reference (arm-lock pattern, `manual_confirm` semantics) but never
imported or copied -- GPL vs. this repo's MIT license.

## 2026-09-29 — dax — HYPOTHESIS FROZEN

`docs/00-hypothesis.md` frozen, **before any policy comparison has been run**, which
is the whole point of the exercise. Append-only from here.

**Frozen deliberately without numeric thresholds on P1 and P4.** Those magnitudes would
have come from F-1 (the SOTA matrix), which is still outstanding, and waiting on it was
blocking the simulator work — the actual critical path. Trade accepted explicitly
rather than silently.

**What makes directional predictions still testable: M4.** The E1 gate came in at
0.002 pt uncontended and 0.03 pt with four sessions in flight, against a 5-point
requirement. So the minimum detectable effect is **~0.1 points of hit rate**, measured
rather than assumed, and a "worse than LRU" claim cannot later be rescued by calling a
2-point deficit noise. F1 and F3's thresholds are now stated against that floor instead
of against a number copied from a paper.

**Added P5**, which M1 makes nearly unavoidable and which is therefore exactly the kind
of thing to write down *before* the sweep: a policy allowed to discard-and-recompute
will beat every offload-restricted policy in the edge topologies at every tool-call
duration swept. Given a measured 40x gap between cross-link fetch and recompute, being
wrong about this would more likely mean our link cost model is misapplied than that the
prediction failed — F5 says so.

**Four costs written into the file so we hold ourselves to them:** directional
predictions permit arguing about magnitude after the fact (the 0.1-pt floor is the
guard); P1/P4 cannot be partially satisfied and "approaching LRU" is not support;
F-1 is still owed, so **attribution** of any observed failure to A1/A2/A3 waits on it
even though **observation** does not; and A3 remains untested by anything measured so
far, since M1-M4 speak only to A1 and A2.

`docs/10-handoff.md` rewritten around the post-freeze state: `sim/engine.py` and
`sim/radix.py` are now the critical path, with `cost.load_stack()` first because it is
small and everything needs it.

## 2026-09-29 — dax — simulator built; E2 sweep launched; interim finding

**Built and validated.** `sim/cost.load_stack`, `sim/radix.py` (multi-tier),
`sim/engine.py`, and policies `lru_drop` / `lru_demote` / `belady`. 46 tests.

**Bridge is EXACT.** LRU-leaf in `server_only` reproduces F-2's miss-ratio curve on
both hit rate and eviction count at 8k / 20k / 50k blocks. F-2 came from the
unmodified upstream cache, so this proves the rewrite left the baseline alone. Two
bugs were found only by running it:

1. Off-by-one -- upstream evicts while `n+1 > cap`, guaranteeing room for the incoming
   block; checking capacity afterwards lets a tier hold one extra. 236 extra evictions
   in 5.16M.
2. **The radix leaf rule has to be per-tier.** Globally, demoting a leaf leaves it
   resident so its parent never becomes a leaf, and a linear chain gives up exactly one
   block before the tier wedges. The per-tier reading is also the physically right one:
   contiguity is a property of the memory you attend from.

### INTERIM FINDING — at small edge capacities the request does not fit at all

Full write-up: `experiments/E2-tier-sweep/finding-01-infeasibility.md`.

At the measured 57,344 B/token, AgentX's median chain is 1,552 blocks = **5.70 GB**.
Against device KV budgets: **68.8%** of requests cannot fit in a Jetson Orin 8 GB,
**31.4%** cannot fit in an RTX 3090. Zero for the 64 GB Jetson and the A100. The first
sweep cell confirmed it independently (`blocked = 3270` of 4,751 = 68.8%).

This is a stronger statement than F4. It is not that the cache is too small for the
working set; **a single request's KV exceeds the whole device budget**, so no eviction
policy can help -- there is nothing to evict that would make room. Every such request
pays full prefill forever.

Consequences, both real:
- **E2:** cells at the two smallest devices measure a regime where policy comparison is
  nearly meaningless. Report them (the infeasibility *is* the finding) but do not read
  P1 off them. `blocked` is now reported per cell so this stays visible.
- **Phase II:** every design direction in `docs/06-design.md` is about eviction and
  placement, which for small devices addresses the wrong problem. Making a Jetson Orin
  8 GB usable needs KV quantisation, chunked prefill with intra-request eviction,
  intra-request offload, or a different model -- none of them an eviction policy. Phase
  II must name which device class it serves.

Caveat: this is (model, device) specific, not a property of "the edge". An int8 KV
halves it; Llama-3.1-8B's geometry roughly doubles it and even the A100 starts blocking.

**E2 sweep running:** 90 cells (3 topologies x 3 devices x 3 regimes x 2 links x 2
policies, 40 sessions, seed 0). ~1.2 min/cell on 7 workers.

## 2026-09-30 — dax — DATA ERROR on a presentation slide, caught in review — FIXED

The memory-versus-hit-rate chart in the 30 September deck had x-axis labels **ten
times too small**: capacities of 3.7 to 294 GB were printed as 0.4 to 29. Caught by a
teammate asking why the device sidebar did not seem to relate to the curve — the
answer being that the devices (4, 8, 40 and 64 GB of cache budget) sat off an axis
that appeared to stop at 29.

Source: a hand-typed label array in the deck generator, not a computation. The
underlying numbers in `experiments/F2-working-set/mrc.json` are correct, the sidebar
hit rates were correct, and the finding stands unchanged. Only the printed axis was
wrong.

**Worth generalising.** Every number in that deck came from a measurement except the
axis labels, which were typed. The typed ones were the ones that were wrong. Chart
labels in future decks should be computed from the same JSON the values come from,
not transcribed — `2026-09-30-context-deck.gen.js` still transcribes them and should
be changed to read `mrc.json` directly.

Also fixed on the same slide: the device sidebar now shows each device's cache budget
alongside its hit rate, so a row reads as a lookup into the x-axis rather than an
unexplained pair of numbers.

## 2026-09-30 — team decision — labgen structural check dropped; reimplementation moved up

**Decision (dax):** we are treating the lab workload trace as realistic on judgement
rather than running the structural acceptance check in `docs/03-workloads.md`
(branching factor, context growth, tool-call arity, prefix-reuse depth against the
measured coding traces).

**Cost, recorded so nobody is surprised later:** the writeup can no longer describe
that trace as "structurally real and only temporally shifted". It is a lab agent we
built. Still usable; a weaker claim. Anyone citing an E3 result should say which.

**What took its place, and why it is more urgent.** Checking the code showed that
**not one published strategy is reimplemented yet** — `sim/policies/` holds only
LRU-drop, LRU-demote and Belady. So of the frozen predictions:

| prediction | testable today? |
|---|---|
| discard-and-recompute beats offload-restricted (P5) | yes |
| gap-to-Belady larger at the edge (P4) | yes |
| **a published strategy loses to LRU somewhere (P1)** | **no — nothing to compare** |

P1 is the central claim and the parameter sweep now running cannot speak to it at
all; it compares our own baselines against each other. The 30 September deck had
explicitly deferred reimplementation past 7 October, which with the go/no-go on
12 October left five days for the largest remaining chunk.

**New commitment for 7 October:** rebuild the timer-based strategy (CacheTTL,
arXiv 2511.02230) end to end, including the control gate — it must reproduce its own
published number in the server-only topology before it may enter the edge sweep. It
goes first because it is the only one of the four with readable source, so it checks
our reimplementation *method* while ground truth still exists. The two from-prose
rebuilds follow, and they are the schedule risk.

This also un-serialises the chain: reimplementing CacheTTL needs its own paper read,
not the whole SOTA matrix, so it can run alongside F-1 rather than after it.

## 2026-09-30 — claude (PACE session, for dax) — E2 tier sweep — the full grid, three seeds, run and committed

```
config:       scripts/remote/pace/e2_sweep.sbatch (+ e2_prep.sbatch, e2_merge.py); tier_sweep defaults
              (4 devices, 4 links, 5 regimes, 3 policies) x sessions 40,120 x seeds 0,1,2
git_sha:      rows carry 4bc5483 / 34b49d7 / 8be9dae / 7495112 -- simulator identical across all (checked)
calibration:  calibration/pace_gpu.yaml (measured), link_profiles.yaml (campus_wan_phoenix, campus_wan_ice
              measured; constrained_100m/10m modelled)
ran on:       PACE Phoenix cpu-small nodes (24 cores), embers; jobs 13756159-61, 13758627-29, 13759518-22,
              13761309, 13761806-11, 13763073, 13763104; prep 13756158 (check.sh PASS, 49 tests, 6-cell smoke)
```

**result:** `results/e2/sweep_7495112_seed{0,1,2}.jsonl`, **1,080 cells per seed, verified
complete** (expected cell set == actual, per seed). 3,240 rows, 348 core-hours. Also
committed: `results/e2/apc_rounds/` (the E1 gate logs the handoff asked for, 2.2 MB).

**verdict:** the rows exist; no verdict against P1/P4/P5 is drawn here by design (the
handoff asks for the analysis to be a separate, agreed step). Two observations that are
about the *data*, not the hypothesis: hit-rate spread across seeds is median 0.67 pt /
p90 2.1 pt at 120 sessions on feasible devices (so three seeds is the minimum, not a
luxury), and `lru_demote`'s TTFT changes ~1% when the link changes 10x, which should be
checked against `cost.py` before being read either way.

**notes — what went wrong, in order:**
1. The handoff's ~7 s / 57 s / 15 s per-cell estimates were the laptop's; cpu-small nodes
   measured 34 / 246 / 36 s at 40 sessions and 140 / 2,100 / 160 s at 120. A seed is ~116
   core-hours, ~6 h on 23 workers, against the 4 h the first jobs asked for (and only
   admins can extend a submitted job). Split by topology, then by device.
2. **embers preempted four times** (1 h 55 min into the first three seeds; then edge_cpu
   seeds 0, 1, 2 at 2 h). `tier_sweep.py` opens its output with "w" and has no resume, so
   the `--requeue` I had set would have wiped completed rows: caught by hand the first
   time, then requeue disabled on old-script jobs and the script made to move existing
   output aside. Nothing was lost. **Recommendation for the runner: append mode + skip
   cells already present.** Preemption is the normal case on embers, not the exception.
3. `sbatch --export` splits values on commas, so `DEVICES=a,b,c` became `DEVICES=a`:
   three edge_gpu jobs ran one device instead of three. One device per job now.
4. The prep script ran `check.sh` twice (once for output, once for exit status): 10 wasted
   minutes on a node. Fixed with PIPESTATUS.
5. `squeue` returns empty under controller load; monitors must not treat that as "done".

---

## 2026-10-11 — E2 analysed for the first time; three cost-model defects found and fixed; E2b launched

**Who:** autonomous Claude Code session on PACE (branch `e2-analysis-cost-model`),
asked to build an evidence-backed problem statement for the TA.

**What:** `edgekv.analysis.e2_report` written and run over `results/e2/` (3,240 rows).
Write-up: `experiments/E2-tier-sweep/result.md` §5; note:
`experiments/E2-tier-sweep/finding-02-link-oblivious-offload.md`.

**Found in the model before any verdict (all confirmed in source):**
1. `tiers.Link.transfer_time` divided bytes by a bits/s figure — link 8× too cheap.
2. `radix._make_room` discarded demotion time; no link queue. `lru_demote` moved
   6.3–10.4 TB per run over a link that carries ~1.7 TB in the simulated span.
3. Per-block promotion with `_make_room` after each block ping-ponged the chain being
   served (4.6 M demotions vs 1.0 M with the chain pinned); RTT per block.
4. `idle_hbm_byte_seconds` = whole fast tier × LLM-call time. Wrong on both factors.
5. `lru_demote` rows show `blocked` 1–808 on devices that fit every chain; cause is
   `_make_room`'s fixed 64-iteration budget failing to drain an overshoot.

**Fixed as cost model v2** (commit `01b57a5`): bits/bytes, per-direction FIFO link
queue, write-back charged to the evicting request, pipelined fetch (RTT once), chain
pinned during fetch, per-session idle-KV by stall bucket, `_make_room` budget scales
with overshoot. `--cost-model legacy` reproduces the committed rows to 1e-9 (4 cells
checked, pinned as a test). v2 is also 3.5–15× faster per cell.

**Verdicts read off v1 (old model, biased toward offload):** P4 directionally supported
on the two feasible devices (Belady − LRU 8 → 18 pt, coding → lab_slow); F3 met on the
two infeasible devices (≤ 1.5 pt). P5: `lru_demote` loses to `lru_drop` in every seed
at the slowest profile (which, units corrected, is ≈ the measured campus link), wins at
0.6–0.8 Gb/s. P1 untestable (no named policy). No numbers from v1's "beats" region are
citeable.

**E2b submitted** (16 jobs, `gts-ag117`/`embers`, IDs in
`docs/13-progress-2026-10-11.md`): edge_gpu + server_only, 3 feasible-ish devices,
links 10 Mb/s / 75 (measured) / 500 / 1,000 Mb/s, 5 regimes, 6 policies (3 old + 
demote-local, cost-aware, stall-offload(300 s)), 40/120 sessions, 3 seeds; plus
sensitivity jobs (edge prefill ×3/×10, KV ×0.5/×0.25 on the small devices,
stall-offload(60 s), legacy-model ablation). Output `results/e2b/`.

**Mistakes this session:** `pkill -f` matched its own shell (the CLAUDE.md gotcha,
again). A test fixture with zero-capacity local tiers made every eviction cascade three
times; the assertions, not the code, were wrong.

---

## 2026-10-12 — E2b complete: corrected cost model, 3,120 cells + sensitivities; verdicts recorded

**Who:** autonomous Claude Code session (branch `e2-analysis-cost-model`).

**What ran:** `scripts/remote/pace/e2b_sweep.sbatch` on `embers` (job IDs in
`docs/13-progress-2026-10-11.md`). Main grid 9 jobs × 13–32 min (cost model v2 is
3.5–15× faster per cell than v1). Sensitivities: edge prefill ×3/×10, KV ×1/×0.5/×0.25,
stall-offload 60 s, amortised ± JIT prefetch, `legacy` and `v2_unconstrained` ablations,
idle-KV characterisation (3 seeds). Every expected cell present; 0 unparseable rows.

**Failure recorded:** the first main-grid run let three jobs append to one seed file;
appends across nodes on `/storage/project` are not atomic → 49/41 corrupt lines and a
few spliced-but-parseable rows. Quarantined (`results/e2b/corrupt-shared-append/`),
one file per job from then on, grid rerun. Caught because a drop-only oracle row
showed 56 TB of link traffic — consistency checks on rows are worth automating.

**Results:** `experiments/E2-tier-sweep/result.md` §5b; `docs/12-problem-statement.md`;
hypothesis "Result entry 1" appended. Headline: at the measured link and 120
sessions every offload-based mechanism (incl. oracle-prefetch amortised stall-offload)
loses to LRU-leaf in every seed; the same mechanisms win in `server_only`; local spill
beats LRU-leaf in all 120 edge cells by 4–5×. Ablation: without the link queue,
offload wins at ≥ 75 Mb/s — the collapse is aggregate link capacity under burst, not
per-transfer price. P4 directional (feasible devices), P5 supported at the measured
link, P2 not supported for offload (request-rate confound drives the regime effect),
P1 untested.

**Negative results worth keeping:** cost-aware == demote-local in every default cell
(it never offloads); at ×10 prefill slowdown it offloads and queues behind itself;
oracle JIT prefetch buys < 4 %; v1's demote numbers carried a ping-pong artefact
(4.6 M vs 1.0 M demotions) on top of the units bug.

### 2026-10-12 — E2b legacy-ablation job 13967075 FAILED (recorded late)

`--cost-model legacy`, `edge_gpu`, `a100_80g`, 120 sessions, all six policies: a worker
raised `KeyError` in `radix.touch` and the pool aborted at 60/120 cells
(`results/raw/pace/slurm-13967075.out`). Surviving rows in
`results/e2b/sweep_e2b-legacy_seed0.jsonl`: `LRU-leaf+demote`, `+demote-local`,
`+cost-aware` only. The ablation table (`result.md` §5b.4) uses only the complete
`LRU-leaf+demote` legacy rows, so nothing cited changes. Not rerun: the v2-only
policies in legacy mode are not a supported combination, and `lru_drop` under legacy
is covered by the pinned reproduction test at 40 sessions. Found while rewriting
`experiments/E2-tier-sweep/README.md`; the 2026-10-11 progress log lists the job ID
without its outcome.

## 2026-10-13 — claude (autonomous, dax approved plan) — E4 runner: dataset decision and groundwork

```
config:       docs/17-runner-plan.md (approved plan), experiments/E4-real-system/README.md (pre-registration)
git_sha:      3b8bff1 (branch runner-battery-clo, off e2-analysis-cost-model)
data:         MATR batches 2017-05-12 / 2017-06-30 / 2018-04-12 / 2019-01-24 (Severson 2019, Attia 2020),
              downloaded from https://data.matr.io/1/api/v1/file/<id>/download (3.0 / 2.0 / 3.2 / 2.6 GB),
              sha256 in /storage/scratch1/7/avandevoorde3/edgekv_data/battery/npz/index.json and data/manifest.yaml
ran on:       login node (download, ingest), Slurm CPU job (last batch + stats)
```

**Decision (recorded, to be confirmed by dax):** the MATR data carry **no licence statement
reachable by machine** — the file API returns no licence field and the project pages are a
JavaScript app whose metadata routes fall back to the SPA. Both papers say only "available at
https://data.matr.io/1". Used for academic coursework analysis; raw files stay in scratch and
are never redistributed; the index records this verbatim and the loader refuses an index
without a licence string. The plan's fallback (CC-BY Zenodo sets) was **not** taken because it
removes the 224-protocol campaign structure the experiment is about; if dax prefers the
fallback, `--index` points at a different ingest and nothing else changes.

**Result:** 139 cells ingested (45 / 46 / 48; the 2018-04-12 batch failed on a NaN cycle life,
fixed, re-ingesting as a Slurm job). 2019-01-24 cell 0: 983 cycles, within-cycle `t` in
minutes (cycle 5: 44.5 min, 747 samples), Qdlin 1,000 points; `barcode`/`channel_id` are
MATLAB empties in that batch; `dQdV` is named `discharge_dQdV` there. Per-cycle raw stream ≈
samples × 6 fields × 8 B (tens of KB). End-to-end runner test passes against a fake vLLM.

**Operational:** two processes were killed on the login node (exit 137) during the ingest;
anything longer than a few seconds now runs under Slurm.

## 2026-10-13 — claude — E4 M0 smoke jobs 14031184 / 14031185: FAILED (storage, then a self-inflicted bug)

```
config:       scripts/remote/pace/runner_smoke.sbatch @ 22b59d1; smoke (2 ch x 5 cycles, K=600) and smoke4 (4 ch x 12, K=300)
ran on:       gpu-l40s atl1-1-01-002-4-0 / atl1-1-03-007-31-0, embers, 1 h
result:       14031184 never served (killed at the 20-min startup deadline, 0-byte server.log);
              14031185 served after 1,133 s, then the campaign crashed on import
```

**Why.** Scratch (Lustre) small-file reads were ~40 ms per file tonight (300 files: 11.8 s on
scratch vs 0.7 s on project storage; `import transformers` from the scratch env took 439 s
on the login node). vLLM's API server spent ~11 min importing before it even spawned the
engine core; in September the same env went banner → engine in 39 s. Diagnosed with
`py-spy dump`, `gdb`, `strace` and `/proc/<pid>/wchan` (`cl_sync_io_wait`). Not a vLLM
bug, not our flags. Then, while 14031185 was waiting for its server, I rewrote
`datasets/battery.py` in the working tree and left `load_cells` as a generator for ~10 min;
the job imported that version and died on `cells.items()`. **Never edit modules under
`src/` while a job that imports the working tree is queued or running** — or submit from a
checked-out commit.

**Kept from 14031185 (measured, L40S, vLLM 0.29.0, util 0.9, max-len 131072):** model
loading 14.32 GiB / 75.8 s; initial free memory 44.05 GiB; `--kv-cache-memory-bytes`
24,147,656,704 → 421,088 tokens (= 57,344 B/token, consistent with calibration); init engine
275.6 s with the AOT compile cache hit (5.3 s); CUDA graph capture 4 s. Zero requests served.

**Changes.** `PYTHONUNBUFFERED=1` and a 45-min startup deadline in the sbatch; `KV=auto`
mode that lets vLLM profile and records the budget it reports; `env.sh` prefers a copy of
the env on project storage (NFS, ~2 ms/file) once it exists; `load_cells(summary_only=)`
and `iter_cells` so `stats` no longer needs ~16 GB (it was OOM-killed twice: exit 137 on the
login node, OUT_OF_MEMORY in job 14031183).

## 2026-10-13 — claude — back-filled entries for the E2b sensitivity runs of 2026-10-12 (jobs that had no log entry)

All `scripts/remote/pace/e2b_sweep.sbatch`, embers, cost model v2, seed 0, A100 + AGX (+ RTX
3090 where noted), one output file per job in `results/e2b/`. Written up in
`experiments/E2-tier-sweep/result.md` §5b.7–§5b.10 and the README's run table; the figures
are `fig10`–`fig12`. These are **seed-0 sensitivity read-outs**, not 3-seed verdicts.

| jobs | what | rows | finding |
|---|---|---|---|
| 13968239–40 | arrival window ×4 / ×16 (28,800 / 115,200 s) at fixed regime, 120 sessions, measured link + `lan_1g` | 180 each | §5b.7: the lab regimes' hit-rate loss is unchanged at a 16× wider arrival window, so it is tool-call *duration*, not request rate (seed 0) |
| 13984821–23 | `--edge-nvme-bytes` 128 GB / 256 GB / 1 TB, 40 + 120 sessions | — | §5b.8 / fig10: whether offload touches the link is working-set ÷ local storage; the 1 TB literal equalled the 40-session working set (1.08 TB) |
| 13986440–45 | few edge sessions (1/2/5/10/20) × server spill space (64+512 / 8+64 / 2+8 GB) × NVMe (1 TB / 128 GB), 5 regimes, 4 policies | 600 each | §5b.9 / fig11: uncontended below ~20 sessions (LRU 95–96 %); stall-offload loses even with one session; a busier cloud changes nothing for drop/local spill |
| 13988400–02 | link faster than measured: `campus_x{2..128}` + `campus_rtt1ms`, 40 + 120 sessions, 6 policies | 420 + 240 + 180 | §5b.10 / fig12: RTT irrelevant; offload break-even at 8–16× the measured link; stall-offload 32–128× |
| 13988509 | low-end links from `docs/14`: cellular 30/5, Starlink 100/15, business 300/30, VSAT 20/20 Mb/s | 480 | §5b.10 / fig12: link-crossing policies lose 10⁴–10⁵× on these |

Also corrected today in the write-ups (inventory pass, `docs/17` §1.5): the v1 span line
("~52 h", "~1.7 TB") → 154 h / ~8 TB upstream at 120 sessions; upstream utilisation 36 % /
"~40 %" → **34 %** (`link_utilisation_a100_80g_v2.csv`); offload bytes "3.2 TB" / "3.3 TB" →
3.1–3.5 TB by regime (3.1 TB in `coding`); AgentX median chain 1,387 blocks (whole trace)
vs 1,552 (finding-01's 40-session sample) now say which is which.

## 2026-10-13 — claude — E4 M0 smoke 14032055: COMPLETED; gates, findings, two agent bugs fixed before M1

```
config:       runner_smoke.sbatch @ 22b59d1+ (project-storage env), smoke4: 4 channels x 12 cycles, K=300, KV=auto
ran on:       gpu-l40s atl1-1-01-002-4-0, 7 min 29 s wall (server up 226 s; campaign 121 s wall = 17.3 h physical)
output:       results/raw/pace/runner/smoke4_14032055/ (38 requests, compare.json), calibration/vllm_kv_budget.yaml
```

**Measured (SM):** vLLM 0.29 profiles **25.22 GiB = 472,192 tokens = 27.08 GB** of KV on an L40S at
0.9 utilisation after 14.32 GiB of weights (spec-sheet subtraction said 32 GB; the kv_bench
calibration at 0.6 utilisation said 10.25 GB). Recorder and `/metrics` agree **exactly** (44,945
prompt tokens, 38,864 cached, 0 preemptions). Every row carries token ids, cached tokens and
TTFT; the per-session prefix property holds on 33/33 pairs (strict form 31/33). Contexts grow
~165 tokens per cycle (426 → 2,236 tokens over 12 cycles); 86.5 % of prompt tokens were served
from cache. Hit TTFT on this GPU: 38–54 ms for 2k-token prompts with ~200 uncached tokens.

**Pre-registered gates on this run:** M0 recorder **fail** (parsed 36/38 = 94.7 % < 99 %;
everything else passed); M1 counters **pass** (after fixing a 0.0-is-falsy bug in the script);
M2a cache model **fail** (within one block on 35/38 = 92 %: `apc_sim` namespaces sessions and
missed the 304-token system prompt three channels shared — the server hit it; the E2 "no
cross-session sharing" convention is wrong for this workload); M2b Engine server_only
**pass** (hit rate 86.47 % vs 86.47 %, 38/38 within one block, chain = prompt + output);
M2c TTFT **fail** as written (3 % within ±10 %: the "fastest row" floor already contains its
own prefill, and at 40 ms a 10 % window is HTTP noise — the gate needs the planned
full-hit floor bench and longer prompts, both of which M1 provides). Contended first-round rows
measured 20–27× the prediction: grammar compilation for the JSON schema on the first requests
(no warm-up rows were issued) plus four simultaneous starts.

**Two agent bugs (would have wrecked M1):** (1) on 2 of the 4 first requests Qwen2.5-7B under
the xgrammar schema emitted a complete decision then **tabs until max_tokens** (finish =
length, unparseable); the agent then wrote a literal `"reason":"unparsed"` fallback into the
transcript and the model **imitated it for the next 10 cycles**, answering "continue" through
37 °C excursions. Fixed: `--structured-outputs-config '{"disable_any_whitespace": true}'` on
the server, a lenient/repairing parser, and a canonical re-serialised decision in the
transcript (never a marker string). (2) The 36 °C anomaly rule flagged 2 of 4 channels within
two cycles: the MATR cells run at **p50 38.0 / p90 40.8 / p99 42.7 °C** under 4C charging
(measured over 154,411 cycles). Limit raised to 43 °C (above p99); capacity-drop and
IR-jump rules fire on 0.02 % of cycle pairs and stay. M1 (14032335) was cancelled before it
started and is resubmitted with the fixes.

**Addendum (M2a re-run with content-keyed replay):** still 35/38 exact. The three misses are
the three *other* channels' first requests: all four first requests were submitted within 1.1 s
and produced their first token in the same step at 1.997 s (the grammar compile stalled the
batch); channel 3's 304-token system prompt was computed first and credited to the other three,
while the timing model, which admits at first-token time, sees four simultaneous admissions and
no computed blocks to hit. A within-batch ordering ambiguity of the timing model under
simultaneous starts, not a hashing error; it will recur only at round boundaries in M1.

## 2026-10-13 — claude — M0b UniLabOS spike 14032350: FAILED at start (interactive prompt); resubmitted as 14032631

The RoboStack Humble + UniLabOS 0.11.3 env (2.2 GB, project storage, `rclpy` imports) is fine;
`unilab` asked "first use? use this working dir? (Y/n)" on stdin and died with `EOFError` under
Slurm. Fixed by seeding `work/local_config.py` from the packaged `example_config.py` and passing
`--config`. `scripts/remote/pace/unilab_spike.sbatch`.

## 2026-10-14 — claude — E2c v3 sweep: first footprint pass SUPERSEDED (unbounded DRAM growth); rerun

Jobs 14031997–14032012 (4 devices × {none, battery_measured, battery_rich}, 136 cells each,
5–7 min per job) finished for A100, AGX and RTX 3090. The `none` rows stand. The footprint rows
are set aside in `results/e2c/superseded/`: the feature and observation stores grew per cycle
with no retention, and the AgentX trace retimed to `lab_slow` spans 160 days = 5,100 cycles,
so the edge-DRAM reservation reached 18–25 GB at 120 sessions — a modelling slip, since a
channel's per-cell stores are kept for that cell's 100 cycles and archived. Fixed in
`footprint.py` (`CAMPAIGN_CYCLES = 100`; DRAM reservation now 2.3 GB measured / 6.4 GB rich at
120 sessions, NVMe archive 23 GB) and the footprint's content hash is now part of a cell's
identity (`data_footprint_sha` in `CELL_KEY`), so a regenerated footprint cannot be resumed
over. Rerun: battery_* for 4 devices + L40S {none, measured} × {spec, vllm} budgets.

**What the first pass already shows (none footprint, GPU edge, LRU-leaf, seed 0, lab_mid/slow):**
first eviction at 4 sessions on the A100 (64 GB spec budget), 2 on the AGX, 1 on the 3090 and
Orin; the hit rate stays 3 points under its 1–3-session plateau from 15 sessions (A100), 6–10
(AGX), 10–12 (3090), 8 (Orin); mean TTFT reaches 1.5× the plateau at 10 (A100) and 4 (AGX).
On the GPU edge the footprint cannot move the LRU line (it lives in DRAM/NVMe, not HBM); the
budget vLLM actually reports is the lever — the L40S jobs test it (27.08 GB profiled vs 32 GB
spec). Analysis: `edgekv.analysis.contention_threshold` (the loader's de-duplication key had
to learn the v3 axes first: it had silently collapsed the footprint variants).

## 2026-10-14 — claude — M0b UniLabOS host spike 14032843: the host RUNS OFFLINE on PACE; actions execute

```
config:       scripts/remote/pace/unilab_spike.sbatch @ ad4932f; RoboStack Humble + UniLabOS 0.11.3 env on project
              storage; `unilab -g unilabos/test/experiments/virtual_bench.json --ak x --sk x --addr http://127.0.0.1:<stub>/api/v1
              --app_bridges none --skip_env_check --disable_browser --backend ros`; stub answers 404 to every cloud call
ran on:       cpu-small atl1-1-02-006-26-2, 11.5 min
output:       results/raw/pace/unilab_spike_14032843/{host.log,stub.log,spike.json}
```

**Result.** The vendored host starts without the Bohrium cloud: it makes exactly **one** cloud
call at start-up (`GET /api/v1/edge/material/download`, logged as "请求启动配置失败: 404") and
carries on; ROS 2 device nodes for `workbench_1` and the PRCXI liquid handler come up and the
host node reports initialised **22 s after launch**; `/api/v1/job/add` and `/job/{id}/status`
behave as documented (status 2 while executing, poll ≈ 2 ms). Plain-argument workbench actions
execute on the virtual device: `move_to_heating_station` 4.6 s, `start_heating` 62.4 s (the
virtual heater's 60 s), `move_to_output` 2.5 s — all three ended ABORTED for *logical* reasons
of my own making: the first action (`prepare_materials`) was posted 2 s before the host node
finished initialising ("Host node not initialized for job"; a jobId whose status stays 0
forever), so material 1 never existed, and `move_to_output` needs `station_id`. Three bugs on
the way, all ours: interactive first-run prompt under Slurm, `pylabrobot` missing from the
env, posting before readiness.

**Decision for the plan (§4):** the cycler's `submit`/`status` actions *can* route through the
real host; the per-action overhead is the ROS action round trip plus 0.5 s polling, small
against cycle times. The PoC keeps the emulated executor as default and the host adapter as
an opt-in (`--unilab-host`) once the readiness wait is folded into it. Licence note: the
virtual devices ran under DP Technology's academic-only terms (nothing copied into `src/`).
Rerun with readiness wait + `station_id`: job 14033213.

## 2026-10-14 — claude — M0b UniLabOS host spike 14033242: ALL FOUR ACTIONS SUCCEEDED through the real host

```
config:       scripts/remote/pace/unilab_spike.sbatch @ c95a3ca (readiness = /api/v1/devices/workbench_1/actions;
              goals without sample_uuids -- the host derives it from sample_material)
ran on:       cpu-small, 81 s of driving after a 12 s host start (HTTP up at 10 s)
output:       results/raw/pace/unilab_spike_14033242/spike.json
```

| action (virtual workbench, plain-argument goals over `POST /api/v1/job/add`) | status | wall |
|---|---|---|
| `prepare_materials {count: 2}` | SUCCEEDED | 0.03 s |
| `move_to_heating_station {material_number: 1}` | SUCCEEDED (station 1, A1) | 2.53 s (device's 2.0 s arm time + ROS round trip) |
| `start_heating {station_id: 1, material_number: 1}` | SUCCEEDED | 60.95 s (device's 60 s heater) |
| `move_to_output {station_id: 1, material_number: 1}` | SUCCEEDED (→ C1) | 4.04 s |

Per-action overhead over the device's own duration: 0.5–2 s (0.5 s status polling plus the
ROS action round trip). The host lists `_execute_driver_command{,_async}` as the device's two
generic actions; the method name travels in the goal. Three attempts were needed, all for
reasons on our side (first-run prompt, missing `pylabrobot`, posting before readiness,
`sample_uuids` as a list). **M0b outcome: the real host is usable for the cycler's
submit/status path**; the adapter in `runner/protocol/executor.py` still needs the readiness
wait and `{code,message,data}` unwrapping from `runner/unilab_spike.py` folded in (deferred
while queued jobs import `runner/`).

## 2026-10-14 — claude — smoke5 14032587 FAILED at start (flag validation); M1 14032586 cancelled unstarted; both resubmitted

`--structured-outputs-config '{"disable_any_whitespace": true}'` is rejected by vLLM 0.29
("only supported for xgrammar and guidance backends": the default backend is `auto`), so the
server died in 1 min. Fixed to `{"backend": "xgrammar", "disable_any_whitespace": true}`
(validated offline against `StructuredOutputsConfig`). smoke5 → job 14033797, M1 → job 14033798.

## 2026-10-14 — claude — smoke5 14033797 COMPLETED (fixes verified); M1 14033798 COMPLETED but truncated by agent flags

```
smoke5:  4 ch x 12 cycles, K=300, L40S, 5.5 min; 49 requests; results/raw/pace/runner/smoke5_14033797/
M1:      8 ch x 100 cycles, K=48, NVIDIA A100 80GB PCIe (atl1-1-01-002-10-0), 44 min; 200 requests;
         results/raw/pace/runner/bat8_k48_14033798/; profiled KV budget 58.80 GB = 1,025,456 tokens
```

**smoke5:** with `disable_any_whitespace` and the repairing parser, 49/49 outputs parse, all four
channels finish 12 cycles; gates M0 pass, M1 counters pass (62,377 / 54,640 tokens exactly), M2a
94 % within a block (the three simultaneous first-round rows, as diagnosed), M2b pass (87.6 %
vs 87.7 %), M2c **pass** (81 % of uncontended rows within ±10 %, median ratio 1.07, L40S fit).

**M1:** the recorder, counters and both cache models pass at scale — 200 rows, recorder =
`/metrics` exactly (656,651 prompt / 619,376 cached tokens, 0 preemptions), `apc_sim` with
content keys **198/200 exact**, Engine server_only 94.35 % vs 94.32 %, 200/200 within a
block; prefix property 191/191. Context grows **174–221 tokens per cycle** (426 → 9,701 tokens
by cycle 43), slightly above the 165 used for the pre-registered prediction; at that rate a
channel holds ≈ 1.2 GB at cycle 100 and 8 channels stay far inside 58.8 GB — no eviction, no
preemption, as predicted. **Completeness gate FAILS**: all eight channels were *flagged* by the
agent between cycles 13 and 43 ("high skew and kurtosis in discharge curve", "sudden capacity
drop") although no configured anomaly rule fired — the dQ(V) features that appear from cycle 11
read as alarming to Qwen2.5-7B. 200 requests instead of ≥ 800; 2,363 s wall = 32.6 h physical.
TTFT: uncontended median measured/predicted **1.31** (4 % within ±10 %): the prefill fit is
the L40S's; the A100 PCIe is slower, so M2c is not evaluable until the A100 calibration exists
(job submitted, `calibration/pace_gpu_a100.yaml`). The contended rows are the first-round pair.

**Fix (agent design, recorded as such):** a "flag" with an empty `anomalies` list now goes
through a human-review gate that returns the channel to cycling (labgen's `manual_confirm`
semantics; counted per channel as `flags_reviewed`), and the prompt states that only the
configured rules constitute a safety anomaly. Resubmitted as M1b.

## 2026-10-14 — claude — M1b 14035925 COMPLETE: 8 channels × 100 cycles, every gate but TTFT passes; A100 prefill calibrated (14035926)

```
config:       runner_smoke.sbatch @ 948200d; 8 channels x 100 cycles, K=48, KV=auto, human-review flag gate
ran on:       gpu-a100 atl1-1-01-002-18-0 (A100 80GB PCIe), 1 h 46 min job (server up 130 s; campaign 6,158 s wall = 83.2 h physical)
state:        Slurm reports PREEMPTED, but the campaign had finished (rc=0, 802 requests) 1 s before; only the
              run.json heredoc was cut off -> reconstructed from server.log/manifest (field `reconstructed`);
              the requeued copy was cancelled so it could not overwrite the directory; backup *_done/
output:       results/raw/pace/runner/bat8_k48_14035925/{compare.json, ...}; figures F1/F2 *_m1b_14035925*;
              calibration/pace_gpu_a100.yaml (hbm, kv, prefill fits; measured)
```

**Completeness gate PASS:** 802 requests (800 channel + 2 campaign checkpoints), 0 errors,
all 8 channels reached cycle 100 (5 `finished`, 3 `stopped` by the agent at cycle 100), 103 min
wall ≤ 2.5 h. The review gate caught **58 ungrounded flags** (52 on one channel, which kept
flagging normal ΔQ(V) features every cycle; 5 and 1 on two others) — without it the campaign
would have ended at cycle 13 again. **Counters PASS** (9,301,913 prompt / 9,134,096 cached
tokens, exactly `/metrics`; 0 preemptions). **Cache model PASS**: 800/802 exact, 99.75 % within
a block. **Engine PASS**: 98.20 % vs 98.20 %, 802/802 within a block; the Engine evicted
nothing — as pre-registered (peak `kv_cache_usage_perc` 2.1 % = 1.27 GB live; at most one
request running at a time). **TTFT gate FAIL, with the cause measured:** with the A100 fit the
uncontended median measured/predicted is 2.11 and 1.3 % are within ±10 %. Binning the 786
uncontended rows by context length at a constant ≈ 216 uncached tokens: TTFT p50 = 33 / 46 /
60 / 74 / 85 ms for prompts of < 5k / 5–10k / 10–15k / 15–20k / 20–24k tokens. **TTFT grows
≈ 2.6 ms per 1,000 tokens of *cached* context** — the first decode step attends over the whole
prefix — and `recompute_time()` prices only the uncached tokens. That is the first omission
the executed runs expose in the cost model (the L40S smokes, with ≤ 2.5k-token contexts, could
not show it). Contended rows: 16 (round starts), ratio 1.6–3.0.

**Workload (F1/F2, `workload_m1b_14035925.json`):** +233 tokens per cycle (226–236), final
prompts 22,855–23,892 tokens = **1.3–1.37 GB of KV per channel**; 8 channels = 10.9 GB, inside
the 60.7 GB budget (this node profiled 60.71 GB; the other A100 node 58.80 GB — a 3 % spread
between two "identical" GPUs); 36 KB raw → 355 B observation → 233 tokens → 13.3 MB of KV per
cycle; tool calls 43 / 45 / 49 min (p10/p50/p90); 8–13 requests per physical hour, steady
until channels finish; server hit rate 98.2 %; TTFT p50/p95 57 / 87 ms; compression guard
K·p95(TTFT)/median gap = 0.0015. The pre-registered prediction (uncontended at 8 channels;
≈ 1.0–1.2 GB per channel) holds with the growth 15–40 % above the 165–200 tokens/cycle assumed.

**A100 calibration (job 14035926, 11.8 min):** prefill fit on the A100 80GB PCIe, HBM↔DRAM and
KV geometry in `calibration/pace_gpu_a100.yaml`; `runner_compare --calibration pace_gpu_a100`.

## 2026-10-14 — claude — M3 submitted; M4 proxy self-tested and three link arms submitted; M5 forks cloned

```
M3 (closed loop, runner_smoke.sbatch, source snapshot at job start): bat48_a100 14041112, bat48_kv40g 14041113,
    bat48_k48 14041115, bat48_kv8g 14041116, bat8_kv8g 14041117, bat8_k12 14041118, bat48_seqs48 14041119,
    bat8_rich 14041120, bat8_step 14041281 (two observations per cycle; cadence implemented today)
M3 open-loop replays of the M1b trace (runner_replay.sbatch): replay_bat8_kv8g 14041159, replay_bat8_l40s 14041160
TTFT-vs-cached-context calibration (ttft_context_bench): A100 14041135, L40S 14041136
M4 (runner_link.sbatch, M1b trace, KV 4 GiB, replay scale 4 = K_eff 12, proxy x12): none 14041431,
    local_cpu 14041432, remote 14041433
```
**M4 link proxy** (`runner/linkproxy.py`): one shared store-and-forward queue per direction, token-bucket
rate + one-way delay, pipelined behind an 8 MB buffer, base latency compensated. Self-test on the login
node at the measured campus profile: 74.71 / 119.4 Mb/s achieved vs 74.66 / 121.2 nominal (+0.07 % /
−1.5 %), RTT 14.61 vs 14.45 ms (+0.16 ms) — pass. Scaled ×12 (0.90 / 1.44 Gb/s): rates within 0.8 %,
RTT +1.3 ms over the 1.2 ms nominal (the asyncio floor; E2 found RTT irrelevant, labelled anyway). ×24
(1.8 / 2.9 Gb/s) still within 1.6 % on rate. First version serialised the delay per chunk and reached
only chunk/owd (5 Mb/s at 4 KiB, 5 ms) — fixed before any run.

**LMCache** 0.5.5 installs cleanly on the torch 2.13 / cu13 env (`edgekv-vllm-lmcache`, 55 s); the
`LMCacheConnectorV1` adapter imports. No fallback needed.

**M5 forks** (outside the repo, `/storage/project/r-ag117-0/avandevoorde3/forks`): TokenCake @ `1901ebf31`
(2026-09-28; now a current-vLLM fork pinned to torch 2.11, not the v0.22 the paper used; API: `vllm_xargs.tokencake.lifecycle_id`, `POST /v1/tokencake/events` stall_started/finished, `--kv-offloading-size` + `--additional-config '{"tokencake":{}}'`), vllm-continuum @ `316a587` (2026-03-19; `--scheduling-policy continuum`). Envs are being built with `VLLM_USE_PRECOMPILED=1 uv pip install -e .` (first attempt failed on an unsupported uv flag, relaunched). `replay.py --engine tokencake` posts the lifecycle and stall events with the recorded tool durations ÷ K_eff.

## 2026-10-14 — claude — M5 fork envs built; TokenCake smoke PASSES; Continuum env rebuilt on its real base

- **TokenCake** (`uv_envs/tokencake`, precompiled wheel for its base, vllm 0.1.dev16962+g1901ebf31 on torch
  2.11.0+cu130): first smoke died — the fork derives `max_model_len` from config.json before
  `--hf-overrides` (`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` fixes it, YaRN kept). Second smoke
  (14041710, smoke5 trace, 49 requests): server up in 215 s with `TokenCakeConnector`, all 44
  stall_started / stall_finished events accepted (HTTP 200), 0 errors, cached tokens within two
  blocks of the recording on 47/47 rows (mean −9.5 tokens: the fork's outputs differ slightly, so
  a session's next prompt misses the tail of the previous output). The `_lru` arm (14041711) ran
  with offload disabled and returned 503 to the events the replay still posted — now the `_lru`
  arms get plain requests. TokenCake runs on the M1b trace at the M4 budget (4 GiB, K_eff 12,
  16 GiB CPU preservation): tokencake / tokencake_lru submitted.
- **Continuum**: the first build pulled the latest nightly wheel for a fork with no upstream
  history (9 commits total) and crashed with `std::bad_alloc` at start-up (ABI mismatch).
  Diffing against release tags: 220 files vs **v0.10.2** (experiments and mini-swe-agent) vs
  1,368+ against 0.11.x — rebuilt with `VLLM_PRECOMPILED_WHEEL_LOCATION` = the PyPI 0.10.2
  wheel (torch 2.8.0+cu128). The 0.10.2 base has `--kv-cache-memory-bytes`, `return_token_ids`,
  `ignore_eos` and prompt-token details, so the same replay client applies.

## 2026-10-14 — claude — M4 link arms and TokenCake M5 runs FAILED at start (4 GiB < vLLM's minimum for 131k); L40S TTFT-vs-context calibrated

`--kv-cache-memory-bytes 4 GiB` with `--max-model-len 131072` is refused by vLLM 0.29 and the
TokenCake fork alike ("7.0 GiB KV cache is needed to serve one request at the max seq len");
jobs 14041431 (link none), 14041802/03 (tokencake, tokencake_lru) died in 2 min; 14041432/33
cancelled before they repeated it. Resubmitted with `MAXLEN=32768` (every recorded prompt is
≤ 23.9k tokens; the YaRN override is unchanged, so the model computes as in the recording).

**TTFT-vs-cached-context, L40S (job 14041136, `ttft_context_bench`, 224 uncached tokens):**
29.4 ms with no context → 64.3 ms at 24k → 75.7 ms at 32k cached tokens; linear fit
**1.41 ms per 1,000 cached tokens**, max residual 0.9 % (`calibration/pace_gpu.yaml`
`ttft_context.server_gpu`). The A100 bench (14041135) is still queued.

## 2026-10-14 — claude — Continuum fork: three start-up/API problems fixed; what its code says before any run

1. `std::bad_alloc` at `import vllm._C`: the second build had reused the compiled extensions left in
   the fork tree by the first (nightly-wheel) build; deleted them and extracted the six `.so` files
   straight from the PyPI 0.10.2 wheel (`/storage/scratch1/.../wheels/`). 2. `transformers` 5.19 was
   resolved (`>= 4.55.2`); the 0.10.2-era code needs 4.x (`all_special_tokens_extended`) — pinned
   4.56.2. 3. `KeyError: 'func_call'`: every request had `job_id=None` (a top-level request field
   the paper's client sets), so all requests were one "job"; and the fork's tool-call parser only
   recognises mini-swe-agent `bash` blocks, so on our JSON decisions no tool is ever identified. The
   replay now sends `job_id` = session and `vllm_xargs.func_call` = the recorded next tool; a
   12-line shim in the fork tolerates a running job's missing entry and accepts the hint
   (`experiments/E4-real-system/continuum_shim.patch`, labelled on every result).

**Read from the code (before results):** `FIXED_THRESHOLD_CONTINUUM = 2.0 s` — the fork pins a
finished request's KV only when the expected execution time of the tool it just called is
≤ 2 s (`set_up_pin`), and for 2 s. On 43–49-minute cycler calls it will, by design, never pin:
the "preview without the estimation in the paper" implements the datacenter assumption
literally. The comparison will say so; the proxy policies in E2 (`StallOffload`,
TTL characterisation) remain the analytical evidence for the long-stall regime.

## 2026-10-14 — claude — M3 results (8 of 9 closed-loop runs + 2 replays): the executed contention cliff; predictions hold

```
runs:      bat48_k48 14041115 (L40S, profiled 27.08 GB), bat48_kv8g 14041116 (8 GiB), bat8_kv8g 14041117 (8 GiB),
           bat48_seqs48 14041119 (max_num_seqs 48, 25.1 GB profiled), bat8_rich 14041120, bat8_step 14041281,
           bat48_a100 14041112 (A100, 60.7 GB); still running: bat48_kv40g 14041113, bat8_k12 14041118
replays:   replay_bat8_kv8g 14041159, replay_bat8_l40s 14041160 (M1b trace, open loop)
state:     several show PREEMPTED in sacct but every one printed "done rc=0" first (preemption hit the teardown);
           --requeue removed from the runner jobs so a requeued copy can never overwrite a finished directory
analysis:  edgekv.analysis.contention_executed -> figures/{F3_executed_contention_m3.png, F6_open_vs_closed_m3.png,
           executed_runs_m3.csv, executed_curves_m3.csv}; runner_compare per run (L40S calibration)
```

| run | channels | KV | requests | hit rate | TTFT p50 / p95 | first lost prefix (cycle) | predicted | waiting max |
|---|---|---|---|---|---|---|---|---|
| bat48_k48 | 48 | 27.1 GB | 4,652 | **25.0 %** | 949 ms / 34.7 s | **43** | 42 | 18 |
| bat48_seqs48 | 48 | 25.1 GB, seqs 48 | 4,549 | 23.6 % | 1,037 ms / 29.4 s | 42 | 42 | 19 |
| bat48_kv8g | 48 | 8.6 GB | 4,736 | **5.5 %** | 2,240 ms / 42.6 s | **16** | 13 | 21 |
| bat48_a100 | 48 | 60.7 GB | 4,677 | 98.2 % | 63 / 102 ms | none | ≈ 92 (only if all channels reach 100; 24 stopped early) | 0 |
| bat8_kv8g | 8 | 8.6 GB | 802 | 87.9 % | 71 ms / 1.38 s | **77** | 79 | 0 |
| bat8_rich | 8 | 27.1 GB, rich obs | 596 | 97.9 % | 99 / 172 ms | none | none | 0 |
| bat8_step | 8 | 27.1 GB, 2 obs/cycle | 1,576 | 99.1 % | 83 / 122 ms | none | none | 0 |
| replay_bat8_kv8g | 8 | 8.6 GB (open loop) | 802 | 87.1 % | 54 ms / 1.34 s | 77 | — | 0 |
| replay_bat8_l40s | 8 | 27.1 GB (open loop) | 802 | 98.2 % | 55 / 74 ms | none | — | 0 |

**The cliff.** With 48 channels on the L40S's 27 GB, the cached fraction stays at 97 % until
cycle 42, then falls to **2 % by cycle 55** and stays there: once the live contexts exceed the
budget, LRU evicts every channel's prefix before it returns, so every request re-prefills its
whole 10–23k-token context, the server saturates (up to 18–21 waiting), and the median TTFT
rises from 70 ms to tens of seconds (p95 35 s). At 8 GiB the same happens from cycle 16. The
pre-registered first-eviction cycles (42 / 13 / 79) came out 43 / 16 / 77. `max_num_seqs` 48
changes nothing about the cache (23.6 vs 25.0 %) and little about TTFT. At 8 channels, 8 GiB
holds until cycle 77 and then costs ~15 points of hits and a 1.4 s p95; 60 GB never evicts.

**Every cache-model gate passes on every run** — the vLLM cache model with content keys is
within one block on 99.2–100 % of rounds (4,594/4,652 exact on the contended 48-channel run),
and the Engine's server_only replay reproduces the server's hit rate to 0.03 points on all nine
(evictions 2.4–3.2 M blocks on the contended runs). Counters agree exactly. The analytical
model therefore predicts *what is cached* through the cliff; what it does not predict is the
queueing that follows (the pre-registered gap).

**TTFT.** With the context-length term (L40S: 1.41 ms per 1k cached tokens) and a floor taken
from the in-process bench, the uncontended median measured/predicted is 1.1–1.9 (1.5 at 8
channels), uniformly: the in-process bench measures `LLM.generate`, not the HTTP + SSE +
scheduler path. A floor/slope probe through the serving path (`runner/ttft_floor_probe.py`,
jobs 14044505 L40S / 14044507 A100) replaces it; the gate is re-evaluated when it lands.

**Agent behaviour under richer input.** With rich observations the model flagged 321 times in
596 requests (all caught by the review gate) and stopped 4 of 8 channels at cycle ≥ 20; with
two observations per cycle it ran 1,576 requests, 99.1 % hits, contexts 31k tokens by cycle 100;
rich contexts reached 41.9k tokens (growth ≈ 420 tokens/cycle, 1.8× summary). At 48 channels
the campaign agent / stop logic ended 15–24 channels before cycle 100 ("stopped"), so the
48-channel runs have 4,549–4,736 instead of 4,800 channel requests.

**Open vs closed loop (F6).** The replay keeps the recorded schedule to within 2.6 ms median
(11 ms max). At the recording's own budget the replayed TTFT is 0.94× the recorded one (same
server, warm); at 8 GiB the replay reproduces the cycle-77 eviction and its TTFT rises to 10–40×
the recording's from minute 80 — the closed-loop campaign at that budget shows the same
onset. The difference between the two loops at 8 channels is therefore small; it will matter
at 48, where the closed loop's answers took seconds.

## 2026-10-14 — claude — A100 TTFT-vs-cached-context calibrated (job 14041135)

In-process bench on the A100 80GB PCIe, 224 uncached tokens: 19.4 ms with no context → 46.9 ms at
16k → 60.4 ms at 24k → 74.4 ms at 32k cached tokens; **1.67 ms per 1,000 cached tokens** (L40S:
1.41). `calibration/pace_gpu_a100.yaml` `ttft_context.server_gpu`. The serving-path probes
(14044505/07) will supply the floor the gate needs; this slope is what `recompute_time()` lacks.

## 2026-10-14 — claude — M4/M5 runs PREEMPTED at ~2 h (13:30); all seven arms resubmitted at replay scale 2

Jobs 14041905/06 (link none, local_cpu), 14041908/09 (tokencake, tokencake_lru) were preempted
by embers after ~2 h with 200–300 of 802 requests replayed and no errors (the remote arm had
already been cancelled for the missing proxy; its resubmission 14044659 and the Continuum pair
14044678/83 were still pending). A 7-hour exposure on L40S nodes is too long for embers today.
Resubmitted all seven arms with `SCALE=2` (effective K = 24: 83 physical hours in ≈ 3.5 h of
wall; proxy scaled ×24, which the self-test holds to 1.6 % on rate; TokenCake's stall estimates
become 45 min / 24 ≈ 113 s, inside its 60 s–1 h window), `--time 04:30:00`, no `--requeue`.
The partial directories of the preempted runs are left in place (names carry the job ids).

## 2026-10-14 — claude — M3 completed: bat48_kv40g (14041113) and the partial bat8_k12 (14041118)

| run | channels | KV | requests | hit rate | TTFT p50 | first lost prefix | predicted | waiting max |
|---|---|---|---|---|---|---|---|---|
| bat48_kv40g (A100) | 48 | 42.9 GB | 4,671 | 61.2 % | 58 ms | **68** | 66 | 15 |
| bat8_k12 (L40S, K = 12) | 8 | 27.1 GB | 344 (preempted at cycle 46 of 100; 2 h 49 min of a 7-hour run) | 95.9 % | 50 ms | none | none | 0 |

bat48_kv40g: eviction at cycle 68 vs 66 predicted; cache gates pass (99.3–99.6 % within a block).
bat8_k12 vs M1b over the 46 common cycles: cached fraction per cycle identical to **0.3 points
(max), 0.04 mean** — the compression factor does not change the cache story, as pre-registered
(TTFT p50 is 1.27× M1b's because this run was on an L40S and M1b on an A100, not because of K).
Not rerun: a 7-hour embers exposure for a check that is already answered. All five
pre-registered first-eviction cycles are now executed: 42→43, 13→16, 79→77, 66→68, 92→none (24
of 48 channels stopped before cycle 100). F3/F6 and `executed_runs_m3.csv` regenerated.

## 2026-10-15 — claude — CacheScout mechanism proxy swept (E2 §5b.12): score ≈ recency, prefetch inert; 120-session slices preempted and resumed

```
config:   scripts/remote/pace/e2b_sweep.sbatch, TAG=cachescout, POLICIES=lru_drop+survival_drop+survival_local_pf+
          survival_local_nopf+survival_demote_pf, TOPOS=edge_gpu+server_only, LINKS=constrained_10m+campus_wan_phoenix+
          cloud_wan+lan_1g, 5 regimes, seed 0, cost model v2, defaults (1 TB NVMe, full server)
code:     src/edgekv/sim/policies/cachescout_proxy.py (commit 8875237), analysis/cachescout_report.py
jobs:     14041390 (40 s, A100) COMPLETED 17 min; 14041392 (40 s, AGX) COMPLETED 18 min; 14041394 (40 s, 3090) COMPLETED 10 min;
          14041391 / 14041393 / 14041395 (120 s, A100 / AGX / 3090) PREEMPTED at 2:00 h with 33 / 12 / 64 of 100 cells
          → resubmitted 2026-10-15 00:5x as 14062472 / 14062473 / 14062474 with --time=07:30:00 (resume skips written cells)
output:   results/e2b/sweep_e2b-cachescout-j*_seed0.jsonl; figures/fig14_cachescout_proxy_v2.png, cachescout_proxy_v2.csv,
          cachescout_proxy_summary_v2.csv
```

**result (40 sessions, 300 paired cells, each proxy vs the LRU variant with the same tiers):**
score alone −1.19 / −0.65 / +0.04 pt hit rate (A100 / AGX / 3090 medians) and 1.07 / 1.04 /
1.00× mean TTFT vs LRU-leaf; with local or cross-link tiers hit rate identical to the matched
LRU variant in every cell and TTFT 1.00–1.05× (worse); learned JIT prefetch changes 1 of 99
local-spill cells. 120-session partial rows: cross-link variant within 1 % of LRU+demote's
collapse (3.1 TB, 9×10⁵ s on `constrained_10m`). Control gate in `server_only`: −0.23 pt,
1.03× — the paper's +10–18 pt is not reproduced and cannot be on a one-agent-per-session
trace; recorded as **control-N/A (approximation)** in `docs/02-sota-matrix.md`.

**verdict:** the mechanism-level claim stands as a negative result: a survival score learned
from gap statistics alone is recency with extra steps; nothing in the CacheScout design that
*can* be expressed on this trace helps in the edge regimes. The claim about its real
multi-agent prefetch remains untested (needs a multi-agent trace; `docs/15`).

**mistakes/notes:** the 120-session slices were submitted with the sbatch default 3 h and
preempted at 2 h; at 120 sessions the cross-link cells take minutes each, so 100 cells need
~6 h on 23 workers. The forked agent that built the proxy exited before its jobs finished;
the write-up was completed by the main session.

## 2026-10-15 — claude — A100 serving-path TTFT floor (job 14044507) and the M2c re-statement

```
job:      14044507 (scripts/remote/pace/ttft_probe.sbatch, A100, 2 min 54 s) → calibration/pace_gpu_a100.yaml ttft_server
          floor_ms 23.61, ms_per_1k_context_tokens 1.836 (through HTTP/SSE, the path the campaign uses)
rerun:    python -m edgekv.analysis.runner_compare --run <A100 run> --calibration pace_gpu_a100 --allow-calibration-drift
          --out <run>/compare_a100floor.json   (bat8_k48_14035925, bat8_k48_14033798, bat48_a100_14041112, bat48_kv40g_14041113)
```

**result:** uncontended median measured/predicted 0.85 / 0.67 / 0.93 / 0.80; within ±10 %: 37 / 0.5 / 45 / 23 %.
Contended ratios by in-flight count on the 40 GiB run: 1.1, 2.3, 2.5, 2.1, 2.7, 3.9, 4.5, 5.7, 6.9, 7.7, 9.8, 11.3, 12.1,
13.0 (1 → 14 in flight). **verdict:** M2c still fails, now by over-prediction (the serving-path floor charges a
per-request cost the pipelined campaign requests do not all pay); the contended column quantifies the pre-registered
queueing gap. Table added to `experiments/E4-real-system/result.md` under M2c. L40S probe 14044505 still PENDING.

## 2026-10-15 — claude — L40S serving-path TTFT floor (job 14044505) and the M2c re-statement on all L40S runs

```
job:      14044505 (ttft_probe.sbatch, L40S, 3 min 42 s) → calibration/pace_gpu.yaml ttft_server: floor_ms 31.52, 1.780 ms/1k ctx
rerun:    runner_compare --calibration pace_gpu --allow-calibration-drift --out <run>/compare_l40sfloor.json on 11 runs
```

**result:** closed-loop 48-channel runs 58 / 65 / 68 % within ±10 % (medians 0.92 / 0.94 / 0.93); 8-channel variants
68 / 31 / 34 % (1.01 / 1.07 / 1.15); open-loop replays 5 / 0.3 % (0.78 / 0.79); smokes 55 / 41 %. Contended ratio by
in-flight count is the same curve on all three 48-channel runs: 1.4, 1.6, 1.9, 3.0, 4.7, 7.4, 9.6, 12.1 at 1, 2, 4, 6, 8,
10, 12, 14 — ≈ 0.9 per extra request, matching the A100 40 GiB run.

**verdict:** M2c still fails as pre-registered (≥ 80 % within ±10 %) on every run, but the residual is a per-request
constant, not a shape error; the queueing slope is now a measured number. Both tables are in
`experiments/E4-real-system/result.md` under M2c. **Next model change:** give `recompute_time()` the context term and
the Engine a per-in-flight-request queueing term calibrated from these runs, then re-state once more.

## 2026-10-15 — claude — CacheScout 120-session slices: 3090 complete, A100/AGX preempted again and resubmitted

```
14062474 (3090, 120 s)  COMPLETED 30 min: 36 remaining cells → 100/100 for rtx3090_24g
14062472 (A100, 120 s)  PREEMPTED at 2:19 h (embers preemption, not the 7.5 h limit): 23 more cells → 81/100
14062473 (AGX, 120 s)   PREEMPTED at 2:13 h: 25 more cells → 62/100
resubmitted with resume (same env, --time=07:30:00): see scratchpad cachescout120_jobs.txt; cells left are the slow
cross-link ones (minutes each at 120 sessions), so each attempt banks ~25 cells before the next preemption.
```

## 2026-10-15 — claude — low-session sweep on the four survey-class links (job 14072788) for the per-link T2a figures

```
config:  e2b_sweep.sbatch TAG=lowlink-lowedge, SESSIONS=1+2+5+10+20, DEVICES=a100_80g+jetson_agx_64g, TOPOS=edge_gpu,
         LINKS=cellular_field+starlink+broadband_business+vessel_vsat, 5 regimes, POLICIES=lru_drop+lru_demote+stall_offload_300,
         cost model v2, seed 0, defaults (1 TB NVMe, full server)
job:     14072788 COMPLETED, 600 cells, wall 149 s (23 workers)
output:  results/e2b/sweep_lowlink-lowedge-j14072788_seed0.jsonl; figures/takeaways/T2a_{business,starlink,cellular,vsat}_*.png
```

**result (A100, lab_mid, stall-offload 300 s at ONE session):** mean TTFT 2,085 s on the business line, 12,537 s on Starlink,
28,007 s on vessel VSAT, 113,834 s on field cellular, vs LRU-leaf's 0.4 s; 97–100 % of it is queueing behind the session's
own earlier transfers (own unloaded fetch 54 / 163 / 814 / 543 s). At 20 sessions: 3.8×10⁵ / 8.3×10⁵ / 7.3×10⁵ / 2.6×10⁶ s.
Note the new rows carry `device_kv_budget_from: spec` (the post-v3 default); `takeaway_figs.load_rows` now treats it as the
pre-v3 default, which it is.

## 2026-10-15 — claude — UMass campus / Science-DMZ link profiles swept (job 14073011) for the per-link T2a figures

```
profiles: calibration/link_profiles.yaml umass_campus (95.6 Mb/s sym., 5.42 ms) and umass_dmz (9.40 Gb/s sym., 3.48 ms),
          literature-measured (Xu et al. SC17 iperf UMass→MGHPCC), measured: false, symmetric assumed
config:   e2b_sweep.sbatch TAG=umass, SESSIONS=1+2+5+10+20+40+120, A100 + AGX, edge_gpu, 5 regimes,
          lru_drop + lru_demote + stall_offload_300, cost model v2, seed 0, defaults
job:      14073011 COMPLETED, 420 cells, wall 793 s
```

**result (A100, lab_mid, stall-offload 300 s):** `umass_campus` behaves like our campus link — 588 s mean TTFT at one session
(71 % queueing), 1.1×10⁵ s at 20; `umass_dmz` is the first swept path where the policy prices honestly: queue share ≤ 1 % at every
session count, mean TTFT 2.2 s at 1 session (own fetch 1.7 s), 3.7 s at 20, and **below LRU-leaf from 20 sessions on**
(6.4 vs 7.8 s at 40; 10.6 vs 12.3 s at 120), because at 9.4 Gb/s the fetch of a context is cheaper than its recompute
(T1: break-even 2–6 Gb/s). AGX the same shape. **verdict:** the shared-link collapse is a property of paths below ~1 Gb/s;
a Science-DMZ-class path is where the datacenter mechanisms start to work again, consistent with §5b.10's 8–16× break-even.

## 2026-10-16 — claude — T4: throughput vs tool-call timescale; GPU queue post-pass, retention proxies, sweep submitted

```
branch:  t4-throughput (off runner-battery-clo): c64a1fc GPU queue + replication + bounds; c7d3b6c pin-TTL and
         predicted-reuse proxies; 46d2443 multi-pass replay + throughput_figs; 50f4655 figure layout
metric:  peak sustainable load = largest achieved request rate (req/s) with p95 TTFT incl. GPU queue wait <= SLO
         (10 s; 2 s and 30 s as sensitivity columns). SLO is an assumption, not sourced; see the stand-up asks.
model:   sim/gpu_queue.py over Engine per_request records: service = recompute(missed tokens, A100 fit)
         + ttft_server context term (23.6 ms + 1.84 us/cached token, job 14044507); one FIFO GPU; arrivals
         closed-loop PER SESSION (next request = previous done + trace gap; done = start + max(service, api)).
         Decode and batching not modelled. Cache state is still evaluated at trace time.
grid:    server_only, a100_80g (64 GB KV), regimes coding/lab_fast/lab_mid/lab_slow, sessions
         30/60/120/240/393/786/1572 (3144 lab_slow, nocache+lru only; >393 = tiled AgentX sessions),
         policies nocache, lru_drop, belady, lru_infinite | ttl_2s, ttl_300s, ttl_learned, pred_ewma, pred_known
         (oracle). --gpu-model fifo --gpu-calib pace_gpu_a100, seed 0. OUT results/t4, TAG t4-j<job> / t4inf-j<job>.
embers:  14108269,72-83 (envelope, 13 jobs), 14108702-05,07-12 (mechanisms, 10 jobs): all still PENDING after
         3 h (embers backlog ~660 pending / 340 running; our priority ~20). Left queued as the free backstop;
         resume skips cells that already have a row.
inferno: dax's decision 17:55 (most urgent project), account gts-ag117-prism: coding+lab_mid x {envelope,
         mechanisms} x {30+60+120+240 (24 CPU, 1.5/3 h), 393 (10 CPU, JOBS=8, 2/4 h)} = 14114830-37;
         capacity anchor L40S 14114838 (APC=1, 2 passes) / 14114839 (APC=0); check.sh + pinned tests 14114840.
         393-session jobs started within 1 min; 24-core jobs waited on free cores.
also:    local development sweep 14108956 (scratch OUT) cancelled; embers capacity jobs 14108748/51/52/53
         (L40S/A100, apc/noapc) still pending.
```

**modelling finding (before any sweep):** replaying the trace's arrival times through an open-loop GPU queue makes a
session queue behind *itself* whenever the modelled prefill is longer than the trace's recorded LLM latency: p95 TTFT
32 s at 2 % GPU utilisation on 30 coding sessions. Per-session closed loop removes it (p95 16 s, p95 queue wait 8 s at
the same cell; the rest is cross-session burstiness at session starts). Recorded as `late_frac`/`span_stretch` per row.

**smoke cells, 30 sessions, A100 fit (single cells, not citeable):** capacity req/s coding: no-cache 0.037, LRU 0.84,
Belady 1.15, pin-TTL 2 s 0.80, pin-TTL 300 s 0.47 (424 blocked inserts), pin-TTL learned 0.79 (TTL 15 s),
pred-EWMA 0.13 (hit 0.69; prediction off by a factor 5.2 geometric mean), declared-duration 0.93. lab_mid: LRU 0.16,
pin-TTL learned 0.148 (TTL 1,166 s, 878 blocked), pred-EWMA 0.09, declared-duration 0.27. no-cache's p95 TTFT is
78 s: a full prefill of a median chain alone exceeds a 10 s SLO, so the floor's peak sustainable load is 0 under any
SLO shorter than that.

**mishaps:** (1) home quota 20.0/20 GB at 09:xx blocked writing anything (same cause as the 10-15 fork start-up
failures); pip + uv caches cleared (-6 GB) with dax's approval; t4_capacity.sbatch sets VLLM_CACHE_ROOT on project
storage. (2) pytest with the 120-session pinned tests, and a 3-worker local sweep, were OOM-killed on the login node
(exit 137; a loaded session is ~14 MB of block-id tuples, 120 sessions = 1.7 GB RSS) and PACE complained; from now on
anything trace-sized runs through Slurm (memory: pace-login-node-rules). (3) a 1 s pin still shields a session from a
request 10 ms later, so "short TTL == LRU" is false; the exact LRU control is TTL 0.

## 2026-10-16 (evening) — claude — T4 first rows: the queue knee measured the start burst; capacity is the headline

```
jobs:    inferno (gts-ag117-prism) 14114830-37 all COMPLETED (6–58 min each; ~16 credits incl. check job);
         embers envelope/mechanism jobs started ~19:00 and are filling lab_fast/lab_slow; stationary
         48 h-window rerun 14119024-40 (embers, TAG t4st) for the knee; capacity anchor moved from L40S
         (nodes drained/busy, 14114838/39 cancelled) to A100 inferno 14119041/42, pending at 19:30.
rows:    results/t4/sweep_t4inf-*_seed0.jsonl (90) + embers rows landing; figures T4a_capacity, T4c,
         T4_rows.csv regenerated by throughput_figs on a compute node.
```

**finding (model):** with E2's 7,200 s session-start window the knee is unusable: at 120 coding sessions the
GPU is 100 %+ busy for hours 1–12 (hour 1: 829 requests, 4,023 GPU-s, p50 queue wait 301 s) and idle after
hour 24; whole-span utilisation 0.14 hides it. Cause: an active AgentX session issues a request every few
seconds (tool gap p50 1.3 s, recorded LLM latency p50 5.5 s) with an 80k-token median prompt, so 5–10
simultaneously active sessions saturate one A100 whatever the policy. Throughput is therefore set by GPU time
per request, i.e. by the hit rate at the resident-session count. dax's decision 19:05: **capacity (requests per
GPU-busy second) is the headline now; the knee is re-run overnight with a 48 h window** (session-start rate as
the load axis; T4a_peak/T4b read only those rows).

**result (capacity req/s, A100, 120 resident sessions, coding → lab_mid):** no-cache 0.046 → 0.046;
LRU 0.212 → 0.081 (2.6×); pin-TTL 2 s 0.193 → 0.081; pin-TTL 300 s 0.133 → 0.083 (34 % / 30 % of inserts
blocked on pinned memory); pin-TTL learned 0.193 → 0.079 (TTL 15 s / 1,047 s; 15 % / 41 % blocked);
pred-reuse EWMA 0.090 → 0.066 (prediction off by 5.8× / 3.5× geometric mean); pred-reuse known
0.294 → 0.116 (1.4× LRU both regimes; 79 % / 93 % of Belady); Belady 0.374 → 0.125; infinite 1.78.
Write-up: result.md §5b.13, takeaways README row 4, docs/12 row C.

**checks:** no-cache capacity identical across regimes (same requests), infinite-memory evictions 0 and
hit 0.96 everywhere, pin-TTL 2 s in lab_mid = LRU to three decimals (69 % of its pins expire unused) —
the controls behave. check.sh PASS + 128 tests on a compute node (job 14114840).

## 2026-10-16 (22:45) — claude — T4 stationary knee, full regime axis, real-GPU anchor; 12 embers slices preempted and resubmitted

```
rows:    341 (223 pressure-window + 118 stationary 48 h-window) in results/t4; embers envelope/mechanism jobs
         14108272-82, 14108703-09 and stationary 14119024-40 delivered coding/lab_fast/lab_mid/lab_slow up to
         786 sessions; the 1,572-session slices and the 393+786 mechanism slices were PREEMPTED at ~2 h
         (Slurm did not requeue them despite --requeue; same as the 2026-10-15 CacheScout slices) and were
         resubmitted 22:45 as 14125273-84 (resume skips finished cells).
anchor:  t4_capacity.sbatch COMPLETED on L40S (14108748 apc / 14108751 noapc), A100-SXM4 (14108752 / 14108753),
         A100-PCIe (14119041 / 14119042). results/raw/pace/runner/t4cap_*/scale_*/replay_summary.json.
```

**knee (stationary):** under p95 TTFT_q ≤ 10 s, coding: infinite 0.184, Belady 0.047, LRU 0.036, declared-duration
0.034, pin-TTL 2 s / learned 0.034 / 0.033, pin-TTL 300 s none (0.032 at 30 s), EWMA none; lab_fast: infinite 0.135,
Belady 0.023, everything else none; lab_mid/lab_slow: only infinite (0.120 / ≥ 0.020). Unloaded p95 TTFT in the lab
regimes is 37–75 s for every finite-memory policy, so the knee separates regimes, not policies. Declared-duration
retention: 1.4× LRU capacity but a lower knee than LRU in coding (fewer, whole-context misses → worse tail).

**capacity, all regimes (LRU, 120 sessions):** coding 0.212, lab_fast 0.095, lab_mid 0.081, lab_slow 0.078 req/s —
the drop is at the first step; pin-TTL 300 s is above LRU only at lab_fast (0.106), where the gaps fit its timer.

**anchor vs model (battery prompts, p50 11.6k tokens):** measured no-cache floor 1.09 req/s A100-SXM (model 1.11,
+2 %), 0.93 A100-PCIe and 0.87 L40S (model 1.11 / 0.97, +16–19 %); measured all-hit ceiling 15.4 (SXM) / 14.7 (PCIe)
vs model 22.3 (1.45× optimistic). L40S ceiling run 14108748 saturated at 8.6 req/s with 484 ms p95 at the lightest
load — inconsistent with the A100 runs and the second L40S floor run on the same node; not used, unexplained.
Pass 2 of the ceiling runs was redundant: pass 1 is already 99.9 % cached (growing-prefix transcripts).

## 2026-10-19 — claude — CacheWise proxy was wrong: overdue sessions ranked as "needed now"; replaced by a conditional-remaining-time predictor

```
trigger: dax, reading the 8/16/32-session figures: "Idk if cachewise should be doing SO badly on coding".
diagnosis (16 coding sessions, compute node): the first proxy (pred_ewma) keyed a stalled session's
  blocks on its predicted return TIME. Once that time has passed the key is in the past, which sorts
  before every session with a future prediction, so an overdue session was never evicted. At a
  typical eviction 11.6 of 13.1 stalled sessions were overdue; the policy chose among the 1-2
  sessions whose predictions were still ahead, i.e. the ones genuinely about to return.
  Result: hit 0.759, 1.12 M evictions, vs LRU 0.955 / 194 k and Belady 0.962 / 162 k.
fixes tested at the same cell: (A) re-predict an overdue session from now: 0.925 / 337 k;
  (B) conditional remaining time -- median of the observed gaps longer than the elapsed wait,
  minus elapsed; none longer -> 2x the longest (session's own gaps once >= 3, else global):
  0.944 / 249 k; known-duration oracle 0.954 / 201 k.
change: predicted_reuse.py gains predictor "cond" (B) = registry `pred_cond`, the CacheWise proxy
  from now on; ewma/known take remaining = max(prediction, elapsed) once overdue; regression test
  `test_an_overdue_session_is_not_protected_over_one_about_to_return`. `pred_ewma` stays in the
  registry and its rows in results/t4 for the record, labelled superseded; it is dropped from the
  figures. Cells for pred_cond: inferno, all regimes, sessions 1-393 (+786 coding/lab_mid).
```

**what this changes in the write-up:** every CacheWise-proxy number in §5b.13, the README row and the three-
policy figures is superseded; the 300 s pin and the learned TTL are unaffected. The lesson is recorded in the
proxy's docstring: a predicted-reuse policy is only as good as its handling of the sessions it got wrong, and
"predicted time already passed" is the common case at lab timescales, not the exception.

**result (pred_cond, inferno 14184006 → 14185860/61 after two decision-identical speed-ups; capacity req/s at
120 / 393 sessions):** coding 0.249 / 0.105 (LRU 0.212 / 0.083; learned TTL 0.193 / 0.092; declared duration
0.294 / 0.118; Belady 0.374 / 0.131), lab_fast 0.106 / 0.070, lab_mid 0.084 / 0.061, lab_slow 0.080 / 0.061.
Prediction factor (geometric mean of predicted ÷ actual) 3.0 coding, 1.7–2.4 lab. **The corrected proxy is
above LRU everywhere**, by 17 % in coding and 3–12 % in the lab regimes; point 3 of §5b.13 rewritten
accordingly (was "worse than recency"). 786-session cells still running (14185861).

## 2026-10-19 — claude — Masih's return-aware policy ported and compared with the T4 baselines

```
source:  origin/mahmed/simulation-code d8f14dd (one commit on the PR #2 tip): ReturnAwareLeaf + hint-noise model,
         in-engine GpuQueue, per-session/request diagnostics. Conflicts with main in engine/radix/tiers/tier_sweep.
port:    src/edgekv/sim/policies/return_aware.py verbatim (getattr guards on burst counters, summary() alias);
         on_session_attached hook added to base/radix; keys return_aware_drop / return_aware_local (oracle).
identity: his branch and main give identical LRU/Belady rows on server_only lab_mid 120 and edge lab_slow 20/120,
         and the port reproduces his policy's hit rates to 4 decimals (0.4403 / 0.9021 / 0.7616 / 0.9665).
jobs:    his-branch cross-check 14200893 (worktree edgekv-masih, +return-time-only variant of his heaps);
         main edge cells 14201323 (results/xcheck_main); T4 grid 14201205 (393/240 still running, slow: exact
         heaps) and 14202069 (8-120 sessions, all regimes, 9 min).
```

**result (capacity req/s, hit, blocked inserts; one A100 64 GB, 120 resident sessions):** coding: LRU 0.212 (0.78, 0),
Belady 0.374, declared duration 0.294, CacheWise proxy 0.249, learned TTL 0.193, **return-aware drop 0.119 (0.60,
4,956 blocked = 28 % of requests)**; lab_mid: LRU 0.081 (0.44), Belady 0.125, declared 0.116, CacheWise 0.084, learned
TTL 0.079, return-aware drop 0.077 (0.42, 1,269 blocked); lab_slow 0.081 vs LRU 0.078. At 30 coding sessions 0.236 vs
LRU 0.844 (563 blocked). Edge cell (campus link, lab_slow, 120): return-aware drop 0.440 vs LRU 0.420, Belady 0.607,
declared 0.583, CacheWise 0.425, learned TTL 0.381 (8,772 blocked); his local-demotion variant 0.902 vs LRU+demote-local
0.957 with 2.7x the evictions. A return-time-only variant of his own heaps (score = predicted return, not return − last)
is lower still (0.386 server lab_mid; 0.403 edge lab_slow), so the score is not the main cause.

**failure points, in order of measured weight:** (1) the policy returns None when every valid candidate's owner is
"busy" (busy from its request's arrival until its LLM call ends), and the engine then admits nothing for that request:
15–28 % of inserts in coding/lab_fast, <1 % in lab_slow; (2) exact global heaps evict the furthest session's chain leaf
by leaf, which at light pressure strips imminent sessions LRU would have left alone (0.76 vs LRU 0.86 at 20 edge
sessions) and keeps dead blocks: 14.7 % of a returning session's blocks are not in its next request (trace
measurement, 120 sessions; a quarter of consecutive requests reuse < half their chain); the 256-LRU-leaf pool the
other oracle (`pred_known`) uses lets those age out; (3) the local-demotion gain is the tier's, not the rule's.
Trace stat and the five-policy figures: `T4a_capacity_by_regime_five_s30-120*.png`, `T4d_*_five_*.png`;
explainer artifact https://claude.ai/artifact/BaxzkqsQApiG2imHhqxiZv.

## 2026-10-20 — claude — Declared step duration with synthetic timing error: one new line on the 8/16/32-session capacity figure

**Ask (dax):** a realistically implementable version of the `pred_known` arm (an oracle on the current
step's length) that uses what an equipment interface could declare, with a literature-informed error
model, as one extra line on `T4a_capacity_by_regime_belady_continuum_cachewise_s8-32_gruvbox.png`; cap 3 h.

**Done.** `DeclaredNoise` + predictor `"declared"` in `sim/policies/predicted_reuse.py` (declaration
`d × (1+e)` fixed per (session, stall); 95 % U(±10 %), 5 % ±U(20–50 %); exact when `noise=None`);
registry keys `pred_declared_s0/s1/s2` (error seeds) and `pred_declared_m10/p10` (fixed ∓10 %), all in
`ORACLE_POLICIES`; `one_cell` disables the noise in coding; row field `declared_noise`;
`throughput_figs` plots the three seeds as one group line (mean, min–max band) with a caption line;
`declared_noise_diag.py` (eviction log, victims' later fate from the trace, first differing decisions).
Tests: `tests/test_retention_proxies.py` (+5). Jobs: 14221637 (36 cells, 95 s), 14221638 (4 cells, 49 s),
diagnostic srun 14221659/14221853, figures 14221806-ish, check.sh 14221660.

**Checks.** Coding cells of all three seeds field-for-field identical to `pred_known` (bypass works, and
the plumbing is the same arm). Realised noise per lab cell: mean e within ±0.004, 50–52 % negative,
4.5–5.4 % outliers, |declared/actual| geometric mean 1.065–1.072; fixed arms exactly 1/0.9 and 1.1.
The three pre-existing lines' CSV values are unchanged (two columns added).

**Result.** The noisy arm keeps 90–97 % of the exact arm's gain over LRU at 16 and 32 sessions in all
three lab regimes (0.7–2.4 % capacity lost); at 8 sessions the exact arm is within 3 % of LRU, so there is
nothing to lose and seed spread dominates. **My pre-registered expectation was wrong on magnitude**: I
expected a −10 % declaration to cost most of the gain through the overdue re-keying (a session declared
short is keyed "furthest away" during its last tenth). It does exactly that (8.8 % of victims overdue at
32 sessions lab_slow, first differing decision evicts a session back in 472 s instead of one back in
3,585 s, earliest-decile time-to-reuse of evicted blocks 2,664 s vs 4,305 s), but the exposure is one tenth
of each stall and one recompute per exposure: 3.4 % of capacity. +10 % is 1.1 % *above* exact (the exact
declaration is not an optimum: it orders by return time, not by the blocks that will be reused).
Write-up `experiments/E2-tier-sweep/result.md` §5b.14; takeaways README row.

**Failures / notes.** None of the runs failed. The smoke run's output went to the scratchpad on the
compute node (not visible from the login node); harmless, the sweep writes to `results/t4`. First
diagnostic listing printed five evictions of the same request as five "decisions"; fixed to one per
eviction instant and rerun. Not done: a robust (interval-tolerant) overdue rule — stated as the one design
implication, not implemented, as the brief asked.

## 2026-10-20 (evening) — claude — T2a with self-interference removed; the queue-wait attribution never ran because it was quadratic

**Ask (dax):** the T2a bottom panel (share of the stall-offload policy's mean TTFT by component vs concurrent
edge sessions, campus link, lab_mid) with the session's self-interference removed.

**Found.** The committed T2a was drawn from rows without the own-vs-other queue-wait split: the split's
attribution job of 2026-10-15 (14074350, 672 cells) was preempted at 2 h with zero rows, and today's first
rerun of just the 14 figure cells (14231457) hit its 90-min limit with zero rows, including the one-session
cell that normally takes a second. Cause: `LinkQueue.reserve` kept every busy segment in a deque, pruned only
segments already finished, and scanned the rest at every reserve to split the wait by owner. On a link
backlogged by hours nothing finishes, so the scan was O(transfers) per transfer; the 120-session cell has
16 M link-crossing moves. Fixed in `eee125c`: one global and one per-owner busy ledger per direction (sorted
starts/ends plus prefix sums, one bisect per query). A brute-force equivalence test on random traffic with
single, shared and absent owners was added. The 1/5/20-session cells reproduce the committed figure's
TTFT and queue wait to the printed digits in 1/5/45 s; the 120-session cell takes 660 s (2.5× the
unattributed run, from the ledger appends) instead of never finishing. 14-cell rerun: job 14234394
(`results/e2b_attrib/sweep_attrib3-j14234394_seed0.jsonl`, 48 GB node, 13 GB RSS, 30 min).

**Result** (`T2a_request_wait_decomposition_vs_sessions_noself.{png,csv}`; `fig_t2a(drop_self=True)` subtracts
the own-queue and own-upload waits from the policy's TTFT and leaves them out of the shares). Self-wait is
the whole queue at 1 session (464 s of a 682 s mean TTFT on the A100), 73 % at 2, a third at 5–10, and
12–17 % at 40–120. Removing it lowers the mean TTFT from 682 to 219 s at 1 session (the own fetch alone),
from 5,656 to 3,876 s at 5, and from 363,074 to 319,845 s at 120; LRU-leaf is 0.4–12 s across the same
points. So the open-loop self-queueing artefact explains the one- and two-session points of the old figure,
and from five sessions up the picture is unchanged: the policy queues behind the other sessions on the link,
and even the optimistic bound (all self-wait removed) is three orders of magnitude above recompute. The
headline T2a is regenerated from the new rows too (same TTFT; its bottom panel now shows the orange
own-wait / magenta other-wait split instead of one queue bar).

**Caveat.** "Self-interference removed" subtracts the recorded self-wait after the fact; it does not re-simulate
a closed loop in which the session's next request is delayed until its transfer lands, which would also move
the other sessions' queues. It is the optimistic bound, stated in the caption.

## 2026-10-28 — claude (autonomous) — E5-offload-timing — when should KV offload happen with 3–8 sessions on a congestible link? (closed loop)

```
config:       experiments/E5-offload-timing/config.yaml
git_sha:      (this commit; built on 2dc8a8e)
calibration:  pace_gpu.yaml (prefill fit, TTFT context term, KV geometry) + thinkpad_cpu_edge.yaml + literature_defaults (edge_hbm, server_hbm, server_nvme) — UNCALIBRATED for the edge device
ran on:       PACE embers, cpu-small/medium. core grid 14554572 (2,016 cells, 36 s), expand 14554574 (3,768 cells, 50 s),
              searches 14554575–14554590, tables/figures 14554783/14554868+. First run under gpu_queue's response
              convention: 14554313/14554347/14554315–23 -> results/e5_respmax/ (kept as the sensitivity).
```

**what:** new closed-loop DES engine `sim/closed_loop.py` (request k+1 arrives at response_end_k + gap_k; one FIFO GPU;
`LinkServer` with demand/background classes, fifo|priority), timing rules `sim/policies/timing.py`, runner
`analysis/offload_timing.py` (AgentX session PREFIXES as pools — AgentX has no short sessions; the battery recording's
last 12 cycles; launch schedules), offline schedule search, figures and tables. `radix.insert` now unions pins (2 lines;
suite 149 pass). 15 new tests.

**result:** on the measured campus link with a 3090-class GPU no offload timing beats retention: retain 14–31 s added
delay per session at 3–8 sessions (similar pool, lab_mid, 8 GB), amortised+JIT 14–61 s, offload-now(300 s)+JIT 67–490 s,
offload every stall 1,398–3,966 s (149 GB, 6.6 h of demand-fetch queueing at 8 sessions); best arm is a better eviction
order (approx. Belady / known return) by 1–5 s. Offline search (exhaustive 15,625/6,561 tables on 4-request prefixes;
coordinate descent on 16–24 stalls): best found = all-retain or retain-plus-one-move, ≤ 2 s better. Battery recording,
8 GB: known-return retention 11–15 s vs LRU 22–31 s at 7–8 channels; offloading every stall +1,500–2,030 s. Offloading
wins only when reload < recompute: ×10 slower prefill with the ×8 link (pressure-aware offload+JIT −16…−29 %), or ×10
prefill on the measured link with a 600 s staggered launch (−12…−31 %); the first stall of a simultaneous launch should
never be offloaded (+100–165 s marginal). Priority link discipline: no effect on the rules worth running. Controls: 40 GB
device — all retain-class arms identical.

**verdict:** NULL for coordinated offload timing on the measured link (P5-consistent: drop/recompute beats offload);
POSITIVE for a pressure gate + cost test (candidate rule in result.md §6).

**notes:** (1) the first full run used gpu_queue's `response_end = prefill_start + max(service, api)`, which hides a 15 s
recompute behind a 20 s recorded call while a fetch wait stays visible — it decided retain-vs-drop by construction;
switched to `prefill_start + service + api` (`response_model="add"`) and kept the old rows as `results/e5_respmax/`.
(2) AgentX has no sessions under 27 requests / 95k peak tokens; pools are prefixes. (3) The battery recording's first
cycles hold 0.1 GB of KV; the last 12 hold 1.2–1.35 GB. (4) A report job read stale bytecode once (4,632 rows instead of
5,784) — rerun with `python -B`. (5) Timelines (215 MB) are gitignored; the PNGs are in experiments/.

**2026-10-28 (evening) — E5 addendum — more sessions / crossover grids** (jobs 14557241 crossover 1,792 cells, 14557242
session ladder 450 cells; figures E5f_*, E5a_*_ladder*). On the measured link, 8 → 32 sessions makes every offloading arm
worse faster than retain (retain 31 → 119 s; amortised+JIT 61 → 754 s). With ×10 prefill on the ×8 link the best arm
changes with load: pressure-gated JIT offload to 12 sessions (−20…−35 %), lazy write-back-on-eviction (LRU+demote) from 16
(−55 % at 16, −54 % at 24, −27 % at 32) because the proactive prefetches collide. Crossover: offloading pays once
prefill_slowdown × link_speedup ≳ 10–20 (8 sessions) or ≳ 5–10 (16 sessions); staggered launch moves the boundary one
step towards offloading; int4 KV removes the pressure instead (every arm identical to 16 sessions). result.md §5.10.

**2026-10-28 (night) — E5 addendum 2 — survey link classes** (job 14560888, 1,728 cells; `E5f_*_literature.*`).
Pressure-aware offload+JIT vs retain at ×1 prefill, 8 sessions: cellular/VSAT/Starlink 0 % (the amortisation test
never fires, the rule degrades to retention), UMass commodity campus −67 %, GT VPN −96 %, lab LAN 1 Gb/s +2 %,
UMass Science DMZ and 10 GbE +28 %. At ×10 prefill the LAN/DMZ columns reach +24…+66 %, the campus paths −11…+7 %,
the slow links stay at 0–2 %. The commodity campus paths are the worst place in the survey to offload; 1 Gb/s is the
boundary; above it the link stops mattering. result.md §5.11.

**2026-10-29 — E5 addendum 3 — "cannot retain everything"** (jobs 14575120 + 14576359, 2,976 cells; `E5g_*`). New
lazy write-back + JIT-prefetch arms (`PredictedReuseDemote`, `PrefetchKnownReturn`) and an unbounded-device loss floor.
At ×1 prefill LRU loses only 10–37 s/session at 8–32 sessions on 8 GB; eviction order is the only universal lever
(−10…−40 %); write-back pays only on a DMZ-class link. At ×10 prefill losses are 118–5,565 s; on ≥ 1 Gb/s links lazy
write-back + JIT recovers 38–89 % (pressure-gated proactive offload best at 8–12 sessions and when staggered, −67…−98 %),
on slow uplinks nothing beats drop+recompute. Stagger alone removes 86 % of the loss at 16 sessions ×10 LAN. First
floor run used the 40 GB device, which holds only ~14 sessions (negative losses at 24–32) — replaced by `unbounded_1pb`.
result.md §5.12.

**2026-11-04 — workload characterisation — arrival burstiness of the sweep workload** (srun 15125442; trace only, no
policy). New `analysis/arrival_burstiness.py` (`extract` on a compute node → `results/arrivals/arrivals_s120_seed0.npz`,
`table`, `plot`, `plot-e5`). 120 sessions, seed 0, start windows 7,200 s (E2/E2b/T4) and 172,800 s (t4st), five regimes,
17,622 requests each. Against a Poisson stream with the trace's own hourly rate (load drift between hours removed), the
variance/mean of requests per window is 2.4–2.9 at 10 s and 5.3–12.2 at 60 s (Poisson 1); 4.0 % (lab_mid) and 6.7 %
(coding) of minutes exceed the Poisson 99.9 % ceiling. Cause: 31 % of within-session gaps are ≤ 0 (a request issued
before the previous answer returned), which `retime_events` leaves untouched, so one session can send ~1 request/s for
minutes (session 100: 252 requests in 20 min in lab_mid). Retiming lowers dispersion above ~30 s but not below. Dropping
the five heaviest sessions (35 % of requests) leaves 60 s dispersion at 3.0–3.3 in the lab regimes. Figures
`experiments/F3-retimed-gaps/figures/arrival_burstiness_w{7200,172800}.png` (+ a CSV per panel) and
`experiments/E5-offload-timing/figures/arrival_burstiness_e5_similar_8_lab_mid.png`. A first draft overwrote the
per-panel CSVs when the second window was drawn; the CSV names now carry the window.
Addendum (same day): the figure was redrawn as a panel-for-panel comparison with a Poisson stream of the same hourly
counts (`plot --regime`; files are now `arrival_burstiness_w{window}_{regime}.png` + `_A/_B/_C/_D/_T` CSVs; the earlier
`arrival_burstiness_w7200.png` / `_w172800.png` are removed). All panels use the first 48 h (96 h for the 48 h window),
so the lab_mid 60 s variance/mean reads 5.4 there (5.3 on the 10th–90th percentile core quoted above); the Poisson twin
gives 1.0, busiest minute 30 against the trace's 62, and 14 % of requests within 1 s of the previous one against 26 %.

**2026-11-09 — E6 — EdgeKV as an in-process vLLM plugin, first draft** (dax: build and test the designed KV manager on
top of vLLM, driven by the simulator workload; decisions: in-process plugin on a recent vLLM, GPU → CPU staging →
server tier behind an emulated link on one node, AgentX-retimed synthetic prompts first). Plan in
`~/.claude/plans/purring-giggling-seal.md`; the whole thing is new code, none of it committed yet.
- **vLLM version.** The pinned env is 0.29.0 (2026-09-09); PyPI had 0.33.0 (2026-11-02). Diffing the 0.33 sdist against
  0.29: the out-of-tree hooks survive (`OffloadingSpecFactory.spec_module_path`, `CachePolicyFactory` module path,
  `kv_transfer_params` per request, `SecondaryTierFactory`), the offloading code moved from "blocks" to "chunks" and
  `CachePolicy` gained request-scoped hooks (`insert(key, chunk, req_context)`, `on_request_access`,
  `on_request_finished(key_groups, ...)`); the managers/scheduler changed by hundreds of lines. Built against 0.33.0 and
  pinned. New env `uv_envs/edgekv-vllm033` (`scripts/remote/pace/build_env_vllm033.sbatch`, job 15376560, cpu-small,
  3.5 min; torch 2.14.0+cu130). `edgekv.vllm_ext.apicheck` (names, hook signatures, the monkeypatch point) passes and
  gates the env's `.complete`. Compute nodes can reach PyPI (checked with an srun curl), so the build ran under Slurm.
- **Idle engine.** `EngineCore._process_input_queue` blocks on its input queue once `has_work()` is False; `has_work()`
  → `scheduler.has_requests()` → `connector.has_pending_push_work()` → `manager.has_pending_work()`. So a manager-side
  JIT timer fires only while `has_pending_work` stays True from arming to firing (the engine spins at 1 ms empty steps
  meanwhile — cost to be measured in the smoke); the 0.33 tier-poll thread can initiate but not submit a promotion
  while idle. Client-side warm requests (`simdrive --jit-warm-request`) kept as the fallback.
- **Code.** `src/edgekv/vllm_ext/`: `costs.py` (B/R/U/F, d_min, eligibility from `sim.cost` + `link_profiles.yaml`,
  dumped as `cost_table.json`), `sessions.py` (declared-return registry; `need_at` = `predicted_reuse._session_key`),
  `gates.py` (stall decision = `PressureAware(cheapest)` + first-stall-after-launch bypass; victim action =
  `PredictedReuseDemote(cost_aware)`; fetch gate; `jit_time`), `linkshape.py` (two `linkproxy.Shaper`s, release times;
  `Shaper` gained an injectable clock), `prompts.py` (64 seeded ids per AgentX hash), `decisions.py` (JSONL log),
  `policy.py` (`DeclaredNeedCachePolicy(LRUCachePolicy)`: sample 256 LRU-oldest evictable chunks, evict the latest
  declared need), `link_tier.py` (`LinkShapedFsTier(FileSystemTierManager)`: jobs complete no earlier than the link
  would deliver them; RETRY while a store is "on the link"), `manager.py` (`EdgeKVOffloadingManager(TieringOffloading
  Manager)`: no write-through; stall gate at `on_request_finished`; headroom pass = lazy write-back / release / drop
  before the policy evicts; JIT promotion via the parent's own lookup path; fetch gate sets an empty `TierFilter` =
  recompute), `spec.py` (`EdgeKVOffloadingSpec(TieringOffloadingSpec)`, swaps the manager class while the parent builds
  the tiers). Orchestrator `src/edgekv/runner/simdrive.py` (closed loop per session, `kv_transfer_params` = declared
  gap / K, AgentX or battery recordings), `src/edgekv/analysis/simdrive_report.py` (`table`, `gates`),
  `scripts/remote/pace/edgekv_vllm.sbatch` (arms lru | cpu_lru | tiering_lru | edgekv_lazy | edgekv_proactive).
- **Tests.** `tests/test_vllm_ext_pure.py` (14, .venv) — two expectations were wrong on first run: at 50–100 chunks
  (3–6k tokens) even a 10 GbE round trip loses to the ~0.3 s re-prefill; only from ~300 chunks does the quadratic
  prefill make KV worth keeping (10 GbE: 500 chunks R 3.4 s vs U+F 2.9 s; campus link never). `tests/vllm_ext/
  test_plugin_cpu.py` (5, the real 0.33 classes on a cpu-small node, no GPU: spec → mmap staging tier + file tier;
  lazy write-back → release → JIT fetch → staging HIT on return; campus link → drop; proactive offload + fetch gate;
  launch bypass). First runs failed on `Locality("remote")` (enum wants "REMOTE"), a duplicate log kwarg, `lock` being
  a property, and a harness bug (the shapers' "pipe free at" mark was taken from the real clock before the fake clock
  was swapped in, so the link looked 584,000 s behind → every write-back priced as "drop"; `LinkSchedule.set_clock`
  now moves the marks). `tests/test_simdrive.py` (4, against `tests/fake_vllm.py`, which now records
  `kv_transfer_params`): consecutive AgentX requests do NOT always extend the chain (sub-agents start fresh chains),
  so the prefix test asserts sharing where the chains share. Full suite 170 passed (4 min).
- **Jobs.** Calibration on 0.33 → `calibration/pace_gpu_vllm033.yaml` (15377060, L40S, pending). Smoke:
  `ARM=edgekv_lazy SESSIONS=6 MAXREQ=6 LINK=lan_10g KV=8 GiB CPU_GB=8 K=1` (15378372) and the same with `ARM=lru`
  (15378381), both pending. Until the 0.33 calibration lands the sbatch falls back to `pace_gpu` (0.29) and says so.
- **15377060 FAILED (calibration on 0.33, L40S, 6 min).** `hbm_bench` and `kv_bench` wrote their sections
  (L40S: pinned D2H 26.4 / H2D 27.0 GB/s; `kv_bytes_per_token` 57344, engine/config ratio 1.0000 — unchanged from
  0.29). `ttft_context_bench` and `prefill_bench` died at engine construction:
  `User-specified max_model_len (33056) is greater than the derived max_model_len (max_position_embeddings=32768)`.
  Cause: vLLM 0.33 `_get_and_verify_max_len` no longer multiplies the derived window by the YaRN `factor` (it follows
  Transformers, which expects `max_position_embeddings` to be the already-scaled value). Fix in bench code
  (`calib/_vllm_common.rope_overrides` now also overrides the flat `max_position_embeddings = ceil(32768 × factor)`;
  same key added to the `vllm serve` line in `edgekv_vllm.sbatch`), verified on a cpu-small node by constructing
  `ModelConfig` for 65,536 and 204,864 tokens (15387468). Not using `VLLM_ALLOW_LONG_MAX_MODEL_LEN` — the rotary layer
  still reads `original_max_position_embeddings` from `rope_scaling`, so this is the proper 0.33 recipe.
  The queued smokes 15378372 / 15378381 would have hit the same error at serve start (`--max-model-len 65536`):
  cancelled unrun. Resubmitted: calibration 15387597 (same OUT file, sections merged per bench), smokes
  15387598 (`edgekv_lazy`) and 15387599 (`lru`), identical parameters. 2.5 h in the embers queue so far without a
  start; L40S partition fully allocated/drained at 16:20.
- **15387597 COMPLETED (calibration on vLLM 0.33, L40S `atl1-1-01-004-33-0`, 14 min, rc 0)** → `calibration/
  pace_gpu_vllm033.yaml` now has all four sections (hbm, kv, ttft_context, prefill). Against the 0.29 file
  (`pace_gpu.yaml`, same GPU class): power-law prefill a 9.37e-6 / b 1.258 (was 9.28e-6 / 1.259); quadratic c1
  7.10e-5, c2 1.14e-9, linear-regime 14.08k tok/s (was 13.97k), crossover 62.1k (was 63.5k); TTFT-vs-context
  1.424 ms per 1k tokens (was 1.41). Everything within ~1% — the version bump does not move the cost tables, so E5's
  numbers carry over; the smoke/grid sbatch picks `pace_gpu_vllm033` automatically now that the file exists. The
  `hf_overrides` recorded in the file include the new flat `max_position_embeddings` (205,128 / 33,096).
- **15387598 FAILED (smoke `edgekv_lazy`, landed on an H200 `atl1-1-02-012-2-0`, 4.4 min).** Smoke check 1 PASSES:
  `Loading out-of-tree offloading spec 'EdgeKVOffloadingSpec'`, 8.59 GB staging region, `cost_table.json` and
  `decisions.jsonl` created, server healthy after 246 s (GPU KV 149,792 tokens at `--max-model-len 65536`, 2.29×
  concurrency). `simdrive` then exited before the first request: `traces/agentx_bridge.py` anchored
  `third_party/agentic-kv-cache` on `__file__`, which under the job's `src_snapshot/` is
  `results/raw/pace/runner/<run>/third_party/...` — the exact gotcha `paths.py` was written for (job 14041907), never
  exercised by this module because nothing had replayed AgentX from a snapshot before. Fixed: `_UPSTREAM =
  paths.REPO / "third_party" / "agentic-kv-cache"`; verified by importing `simdrive.agentx_sessions` from a copied
  `src` with `EDGEKV_ROOT` set (6 sessions, 36 requests). `declared_noise_diag`, `grignard_profile`, `working_set`
  carry the same `parents[3]` pattern but are analysis scripts never run from a snapshot — left alone. 15387599
  (`lru` twin) cancelled unrun. Resubmitted with identical parameters: 15408195 (`edgekv_lazy`), 15408196 (`lru`).
  Note: the sbatch accepts any of l40s/a100/h100/h200; fine for a function smoke, but grid cells must pin one GPU
  class (`--partition`) so arms are compared on the same prefill speed.
- **2026-11-10 01:19 — 15408195 (smoke `edgekv_lazy`, H200 `atl1-1-02-012-16-0`) RUNNING; first look at 20/36
  requests.** Check 1 passes again (server up in 120 s). The plugin acts on the real engine: s0's first stall (590
  chunks, declared 133 s) → `offload` ("first stall after launch, round trip < recompute": R 4.3 s vs U 1.7 s), two
  write-back jobs 1.88 + 0.29 GB released by the emulated 10 GbE after 1.50 / 1.28 s, `jit_armed` at
  t_return − F(590) − backlog (lead 1.73 s), `jit_fired` on time (519 chunks still only on the server), s0 chunks
  `release`d under pressure because the server copy was valid; small/early batches dropped (R < U+F). Three defects
  found and fixed in `vllm_ext` while the run continues (the queued `lru` twin never imports `vllm_ext`, so its
  snapshot is unaffected; `simdrive.py` is left untouched until it has started):
  (a) **log flood** — while a JIT timer is armed `has_pending_work` keeps the engine stepping every ~1 ms and the
  headroom pass re-judged the same victims each step: 210k `drop` + 33k `release` lines (113 MB) in 15 min. Now a
  drop/release verdict is remembered per chunk until it is evicted or re-stored, and the pass runs only when the free
  count moved or 100 ms passed.
  (b) **gap 0 = session end** — `parse_params` treated `declared_duration_s: 0.0` as "no further request"; AgentX
  fan-out produces 0-gaps, so 9 of the first 10 stall events were `session_end` and those chunks sorted as never
  needed. 0 is now a declaration (t_return = now); only null/`final` ends a session.
  (c) **victim pricing per batch** — `victim_action` priced R, U, F on the 64-chunk sample, so every batch looked like
  a 0.3 s recompute → drop, regardless of the 737-chunk prefix it belonged to. Now priced as the simulator's
  `PredictedReuseDemote(cost_aware)`: upload = the batch, fetch and recompute = the prefix up to the deepest victim
  (vLLM's LRU ranks a request's chunks tail-first, `(request_rank, -position)`, so the sample is the prefix tail —
  same leaf-first order as the simulator's radix tree). Finished sessions → drop.
  Also added: a `return` event per tool return (chunks ready / pending / server-only / gone and the first hole) and
  `job_done` for promotions — needed because s0's returns got exactly 12,160 cached tokens (190 chunks) twice
  although 519 chunks were fetched in time; cause not yet known. Tests: pure 16 (2 new), CPU-node integration 5
  (15414953), all pass. The `expected_prefix_tokens` column of this run is wrong (compares with the *previous*
  request; AgentX interleaves a 6-chunk orchestrator chain with the main chain, so e.g. s5 ordinal 3 shows 0 while
  the server correctly hit 29,760 tokens) — to fix in simdrive after the lru twin starts.
- **15408195 COMPLETED (smoke `edgekv_lazy`, H200, 50 min wall, rc 0; results in
  `results/raw/pace/runner/smoke_edgekv_lazy_15408195/`).** 36/36 requests OK, 0 errors, workload wall 2870 s.
  Against the five pre-registered checks: (1) PASS. (2) PASS — `writeback` ×2 (2.17 GB), `job_done` ×2 (link
  transfer 1.50 / 1.28 s = the 10 GbE profile), `release` of the written-back chunks under pressure; bytes up
  2.17 GB (from the decision log — `link_counters.json`/`edgekv_counters.json` were NOT written: the engine core is
  torn down in `mode=abort timeout=0s` and the manager's `shutdown()` never ran → counters now snapshot to disk
  every 10 s). (3) PASS — s0's JIT fired 1.73 s before the declared return and fetched 519 chunks (1.9 GB); the
  return cached 12,160 tokens, which IS the whole reusable prefix (s0 ordinal 1 shares only 190 blocks with
  ordinal 0 — AgentX chain fork), so the "12,160 cap" I chased was the trace, not the plugin. (4) pending the `lru`
  twin (15408196 still queued); this arm: 22 returns with a reusable prefix, cached/expected tokens = 478,912 /
  652,608 = 0.73, return-TTFT p50 0.30 s, mean 0.59 s, p95 1.51 s (expected prefix recomputed offline as the
  longest common prefix with ANY earlier request of the session; the logged column compares with the previous one
  and is wrong for AgentX). The 6 short returns (s1/2, s5/4, s0/2, s3/2, s4/3, s1/4: 0–2.6k cached of 19–47k) are
  all returns after a pressure window — their chunks were dropped by defect (c) (per-batch pricing) rather than
  written back. (5) RECORDED — `cput=06:42:24` over 50:18 wall = all 8 allocated cores busy for the whole run;
  the JIT-armed idle spin (engine stepping every ~1 ms, plus the un-rate-limited headroom pass) is the prime
  suspect; the `lru` twin gives the baseline. Decision log: 1,183,173 `drop` + 33,253 `release` lines (defect (a)).
  Final event counts: offload 1, writeback 2, job_done 2, jit_armed 6, jit_fired 2, jit_skipped 3 ("nothing on the
  server": in lazy mode nothing had been written back for those stalls), retain 19, session_end 16 (10 of them
  0-gap misreads, defect (b)).
  → Resubmitted `edgekv_lazy` with defects (a)–(c), the counters snapshot and the `return` placement event as
  **smoke2 15416255** (same parameters; `src_snapshot` differs from 15408195 in `vllm_ext/` only — `simdrive.py`
  untouched so the queued `lru` twin runs the same orchestrator).
- **02:33 — 15408196 (`lru` twin) RUNNING on an H200 (`atl1-1-03-020`, same GPU class as 15408195; server up in
  131 s).** Its `src_snapshot` is taken, so `simdrive.py` is now fixed: `expected_prefix_tokens` = longest common
  prefix with ANY earlier request of the session (`_common_prefix`), and `simdrive_report.table` rebuilds that map
  from `run.json`'s workload parameters (`expected_prefix_map`) so runs recorded before this fix are scored the same
  way; new columns `reusable_returns`, `reusable_ttft_p50_s`, `reusable_ttft_mean_s` (TTFT over returns that had a
  reusable prefix — the quantity the design acts on). Snapshot note: 15408196 (lru) and smoke2 15416255 (queued)
  will therefore differ in `simdrive.py` by this measurement column only; server-side metrics are unaffected.
- **15408196 (`lru`) and 15416255 (smoke2 `edgekv_lazy`, defects a–c fixed) COMPLETED, both H200, 50 min, rc 0.**
  Table (`simdrive_report table`, expected prefix rebuilt from the workload), 22 returns with a reusable prefix:
  | run | cached/expected | reusable-return TTFT p50 / mean (s) | write-backs | JIT fired | GiB up / down |
  |---|---|---|---|---|---|
  | lru 15408196 | 0.684 | 0.341 / 0.633 | – | – | – |
  | edgekv_lazy 15408195 (smoke1) | 0.734 | 0.349 / 0.595 | 2 | 2 | 2.0 / 1.8 (from the log) |
  | edgekv_lazy 15416255 (smoke2) | 0.734 | 0.345 / 0.593 | 30 | 9 | 7.24 / 5.13 |
  Check 4: edgekv_lazy ≤ lru on return TTFT (mean 0.59 vs 0.63 s; p50 equal) — PASS but by a hair, and smoke2's
  fixes changed nothing in the hit rate although 7.2 GB went up the link and 5.1 GB came back. Check 5: lru's
  `cput` (06:43:28) equals edgekv's (06:41:28): the 8-core figure is the vLLM/API-server baseline over the
  allocation, not the JIT idle spin — the spin is not measurable this way; recorded, no action.
  Gate agreement (`simdrive_report gates`): 30/30 (smoke2), 20/20 (smoke1).
  **Why smoke2 did not gain:** the new `return` placement events show every short return with `gone` chunks (in
  neither staging nor server) and a hole near the head (e.g. s1/2: ready 40, pending 367, gone 330, first hole
  at chunk 40). `policy_evicted_by_need` = 6,125 chunks vs ~2,100 write-back + 650 drop + 720 release verdicts:
  a 600-chunk store burst (one 40k-token request) evicts far past the 64-chunk headroom pass, so most evictions
  never got a verdict — and because the pass judged tails first, a session's tail was written back while the
  burst silently took its head, making the server copy useless (the prefix cache stops at the first hole).
  This is the "headroom vs synchronous eviction" risk from the plan, realised.
  **Fix (d):** the verdict moves into the eviction path. `DeclaredNeedCachePolicy.evict()` asks the manager
  (`policy.verdict` → `manager._judge`) about the chunks it is about to take; chunks of a preserve-eligible prefix
  are *held* (skipped like protected chunks, logged `hold`) and written back at the end of the step; the hold ends
  when the copy lands (`job_done`) or fails. If holding leaves fewer evictable chunks than the store needs,
  `evict()` returns None → vLLM refuses that GPU→staging store and keeps the block on the GPU
  (`policy_store_refused`). The verdict is now for the **whole prefix** (`victim_action`: preserve iff
  U(chunks not on server) + F(N) < R(N), N = the session's chunks; an older sub-agent chain is priced alone;
  finished sessions drop) — per-depth pricing would still have dropped heads behind preserved tails. The
  headroom pass becomes a write-ahead sized to the running requests' prompts (`_write_ahead_chunks`, capped at
  half the staging tier). JIT promotions that fail for staging space (`MISS` on a key known to be on the server)
  retry every step until the session is actually back (`jit_retry` / `jit_abandoned`); the admit check discounts
  held chunks. Tests: pure 16 (victim test rewritten for whole-prefix pricing), CPU-node integration 6 (new:
  `test_burst_eviction_holds_preserve_eligible_chunks_until_the_copy_lands`; the JIT test now needs the clock to
  advance while held chunks' write-backs land), simdrive 4, linkproxy 3 — all pass.
  → **smoke3 15420423** (`edgekv_lazy`, same parameters, pinned to H200 with `CALIB=auto`). Also queued:
  calibration on an H200 → `calibration/pace_gpu_h200_vllm033.yaml` (15418509) so `CALIB=auto` can price R(n)
  for the GPU class the grid runs on; `scripts/remote/pace/e6_grid.sh` (30 cells, dry-run checked) waits for
  smoke3.

- **2026-11-10 (E6, M4/M5) — H200 calibration done; it changes the grid.** Job 15418509 (H200, 6m53s) →
  `calibration/pace_gpu_h200_vllm033.yaml` (hbm, kv, ttft_context, prefill; never hand-edited). Prefill
  power law a=3.164e-6 b=1.252 (L40S: 9.369e-6 / 1.258); quadratic linear-regime 45,150 tok/s (L40S 14,080,
  3.2×), crossover 60,070 tokens; TTFT 0.937 ms per 1k context tokens (L40S 1.424). Consequence, from the
  cost tables (`CostTables`, K=1, no backlog): on an H200, R(600 chunks = 38k tokens) = 1.40 s while the
  10 GbE round trip U+F = 3.52 s, so **nothing is preserve-eligible on any configured link ≤ 10 GbE**
  (lan_10g, lan_1g, campus_x16, campus_wan_phoenix all `n` at n = 100…900). On the L40S tables lan_10g is
  eligible from ~300 chunks; the design's edge GPU (Jetson/RTX class) would cross at ~1 GbE. The earlier
  smokes wrote back only because they priced an H200 with the L40S tables (`CALIB=pace_gpu_vllm033`).
  So smoke3 as queued (15420423, `CALIB=auto`, lan_10g) would have exercised none of fix (d): every verdict
  DROP, no holds, no write-backs — a valid "edgekv ≡ drop" control, but not a test of the hold path.
  **Action:** added UNMEASURED rack-local sweep points to `calibration/link_profiles.yaml` — `lan_25g`
  (boundary at ~600 chunks, inside the `similar` pool's 300–900), `lan_40g` (eligible from ~40 chunks),
  `lan_100g` — same 0.5 ms RTT as lan_10g so the axis is bandwidth only (the file already carries hand-written
  `measured: false` points, `campus_xN`; `tests/test_tiers.py` 14 pass). Cancelled 15420423; **smoke3 is now
  15431391** (`edgekv_lazy`, 6 sessions × 6, sim, LINK=lan_40g, H200, CALIB=auto; baseline stays
  `smoke_lru_15408196`, also H200). `e6_grid.sh` links → `lan_10g lan_25g lan_40g lan_100g` (lan_10g kept as
  the everything-drops control; campus_*/lan_1g dropped from the grid because on an H200 they are
  behaviourally identical to it). Still 30 cells, dry-run checked, not submitted. The write-up must say the
  grid's GPU is ~10× the edge device the design targets and that the link axis is shifted accordingly;
  `recompute_scale` was deliberately NOT used to fake a slower GPU (it would only change the estimates, not
  the measured recompute, so the TTFT benefit would be mismeasured). Server tier root is `/tmp` xfs
  (node-local disk); smoke2's transfers were exactly link-bound at 1.25 GB/s — at 40/100 GbE the disk may
  become the bottleneck; `job_done.transfer_s` vs the scheduled time will show it (LinkShapedFsTier releases
  at max(fs, link)), to be checked on smoke3.

- **2026-11-10 (E6, M4) — smoke3 15431391 COMPLETED: fix (d) works; edgekv_lazy now clearly beats lru.**
  `edgekv_lazy`, 6 sessions × 6 requests, `similar`, lab_mid, sim schedule, K=1, **lan_40g**, 8 GiB GPU KV, 8 GiB
  staging, H200 (`CALIB=auto` → `pace_gpu_h200_vllm033`), 49 min wall, rc 0, 36/36 requests, 0 errors.
  Server root `/tmp` xfs. Baseline `smoke_lru_15408196` (same workload, H200).
  | run | cached/expected | reusable-return TTFT p50 / mean | return TTFT p50 (all 30) | write-backs | JIT fired | GiB up / down |
  |---|---|---|---|---|---|---|
  | lru 15408196 | 0.684 | 0.341 / 0.633 s | 0.614 s | – | – | – |
  | edgekv_lazy smoke2 15416255 (lan_10g, L40S tables) | 0.734 | 0.345 / 0.593 s | 0.615 s | 30 | 9 | 7.2 / 5.1 |
  | **edgekv_lazy smoke3 15431391 (lan_40g, H200 tables)** | **0.902** | **0.245 / 0.522 s** | **0.352 s** | 35 | 8 | 15.1 / 8.7 |
  Checks 1–4 pass (4 clearly now: reusable-return TTFT p50 −28%, mean −18%); check 5 cput 06:35:44 ≈ lru's
  06:43 (allocation baseline, as before). Gate agreement 28/28. **`return` placement: 29 of 30 returns have
  `gone` = 0** (smoke2: a hole near the head on every short return); 182 holds, `policy_store_refused` = 0 (holding
  never starved a GPU→staging store), `policy_held` 628, `held_now` 0 at the last snapshot. Disk is not the
  bottleneck at 40 GbE: 512 chunks / 1.75 GiB landed in 0.377 s vs 0.376 s scheduled; small jobs show a
  20–80 ms floor (fs latency), negligible against the sessions' R(n).
  The one imperfect return — s4/3, 41 ready / 267 gone — is the design working at the boundary, plus a wart: when
  s4's 308-chunk prefix came up for eviction a JIT download was on the link, the loaded F rose 0.23 → 0.40 s,
  U+F (0.63) > R (0.58) → DROP (correct: loaded costs, and lan_40g on an H200 is the boundary for ~300-chunk
  sessions). 200 ms later the backlog had cleared and 41 *other* chunks of the same prefix were priced afresh →
  WRITEBACK + JIT fetch of a tail whose head was gone (150 MB each way, zero gain).
  **Fix (e):** a DROP verdict on a session's whole prefix sets `st.drop_marked` for the rest of that stall (reset by
  the next request, as before); later batches of the prefix drop without re-pricing, reason
  "drop-marked (stall start, or earlier prefix verdict this stall)". Test:
  `tests/vllm_ext/test_plugin_cpu.py::test_prefix_drop_verdict_sticks_for_the_rest_of_the_stall`; pure 16 +
  simdrive 4 pass; ruff clean. Integration run on cpu-small pending (result below). Known: `edgekv_counters.json`
  is the last 10 s snapshot (engine abort shutdown), so its `drop` (38) lags `decisions.jsonl` (198: the extra 160
  are session-end drops); `decisions.jsonl` is authoritative.
  Note for the write-up: smoke3's win is on a 40 GbE link against an H200 — ~10× the design's edge GPU, so the
  equivalent edge-device regime is a ~1–4 GbE link; the grid's lan_10g cells are the "recompute wins" control.
  Integration tests on cpu-small: job 15446442 → **7 passed** (15444836 also passed, exit 0, but its pytest output
  went to the compute node's local /tmp; a first `srun` attempt was killed by my own 25-min wrapper timeout while
  still queued — not a test failure).

- **2026-11-10 16:50 (E6, M5) — first grid SUBMITTED: jobs 15446649–15446679 (30 cells).**
  `SUBMIT=1 scripts/remote/pace/e6_grid.sh`; the name → job-id map is in
  `results/raw/pace/runner/e6_grid_submit_2026-11-10.txt`. All cells: `agentx/similar`, 8 sessions, lab_mid, seed 0,
  max-req 10, 8 GiB GPU KV, 8 GiB staging, `fixed:1`, pinned `gpu-h200` + `CALIB=auto`
  (→ `pace_gpu_h200_vllm033`), src snapshot per job (fix (d) + (e)). Arms × links × schedules: lru, cpu_lru once per
  schedule (`_nolink_`); tiering_lru, edgekv_lazy, edgekv_proactive × {lan_10g, lan_25g, lan_40g, lan_100g} × {sim
  (2 h), stagger600 (3.5 h)}; plus K=4 cells for the two edgekv arms on lan_10g/sim (`link_scaled_by_K`). First real-
  server run of proactive mode is inside this grid. **Do not edit `src/` until every cell has started** (each
  snapshots it at start). Expected: lan_10g cells = everything-drops control (edgekv ≈ cpu_lru ≈ lru on cached
  fraction, zero write-backs); lan_25g the boundary (long chains preserved, short ones dropped); lan_40g/lan_100g
  the win (smoke3: cached/expected 0.90 vs lru 0.68 at 40 GbE); tiering_lru (write-through) should spend far more
  link bytes for a hit rate at best equal to edgekv's.

- **2026-11-11 10:20 (E6, M5) — grid progress: 3 of 30 cells done** (one every ~3 h; `gpu-h200` has ~740 pending jobs
  and `embers` priority ≈ 21). All three on H200, rc 0, 80 requests / 72 returns / 55 reusable returns each, sim schedule:
  | cell | job | cached/expected | reusable-return TTFT p50 / mean | return TTFT p50 (all) |
  |---|---|---|---|---|
  | lru | 15446649 | 0.609 | 0.555 / 0.687 s | 0.619 s |
  | cpu_lru (8 GiB staging) | 15446650 | 0.611 | 0.475 / 0.665 s | 0.570 s |
  | tiering_lru lan_10g (write-through) | 15446651 | **1.000** | **0.738 / 0.881 s** | 0.738 s |
  Reading: the stock tiering manager writes every chunk through to the (uncapped) server tier, so every return is
  a hit (cached/expected 1.0) — and still the slowest: the 10 GbE fetch of a 20–40k-token prefix (1–2 s loaded)
  costs more than the H200's recompute. This is the E5 claim in the real system at lan_10g: write-through across a
  link that is slower than recompute hurts even with a perfect hit rate. cpu_lru barely moves the cached fraction
  (0.611) but trims TTFT p50 (CPU→GPU reloads are cheap).
  **Gap:** tiering_lru cells have no `link_counters.json` — `LinkShapedFsTier.write_counters()` is only called by
  the EdgeKV manager (snapshots / shutdown), and the stock manager never calls it. The Slurm epilogue's
  `du -sh $SERVER_ROOT` gives the stores: **31 GB** written to the server tier in this cell (vs smoke3 edgekv's
  15 GB up over 36 requests at lan_40g). Fix (periodic self-write inside the tier) is deferred until every grid
  cell has started (`src/` is snapshotted at job start); the report will take bytes-up from `du` for these cells.

- 2026-11-11 (E6, grid progress 5/30). tiering_lru at lan_25g (15446652) and lan_40g (15446653) completed, rc 0, 80/72/55
  requests/returns/reusable-returns, 31 GB each to the server tier (epilogue `du`; still no `link_counters.json` for the
  stock manager, see the 3/30 entry). With lan_10g this is the write-through arm's link axis on the H200:
  | link (tiering_lru, sim) | job | cached/expected | reusable TTFT p50 / mean | return TTFT p50 |
  |---|---|---|---|---|
  | lan_10g | 15446651 | 1.000 | 0.738 / 0.881 s | 0.738 s |
  | lan_25g | 15446652 | 1.000 | 0.417 / 0.528 s | 0.496 s |
  | lan_40g | 15446653 | 1.000 | 0.336 / 0.448 s | 0.372 s |
  | (lru, no link) | 15446649 | 0.609 | 0.555 / 0.687 s | 0.619 s |
  Reading: a perfect hit rate across the link beats stock vLLM only once the link is ≥25 GbE — the fetch of a whole
  20–40k-token prefix crosses the H200's recompute time between 10 and 25 GbE, exactly where the cost tables put the
  H200 boundary (log entry 2026-11-10). So the link axis chosen for the grid brackets the boundary in the real system
  too. The edgekv arms' job is now to match tiering_lru's TTFT at 25–40 GbE with far less than 31 GB on the link, and
  to match lru at 10 GbE (drop everything) instead of paying 0.738 s. tiering_lru lan_100g (15446654) running;
  24 cells pending (edgekv_lazy/proactive, stagger600, K4).

- 2026-11-11 (E6, grid progress 7/30). tiering_lru lan_100g (15446654) and the first EdgeKV cell, edgekv_lazy lan_10g
  (15446655), completed, rc 0, 80/72/55 each.
  | arm (sim, H200) | job | cached/expected | reusable TTFT p50 / mean | writebacks / drops / jit | server tier |
  |---|---|---|---|---|---|
  | tiering_lru lan_100g | 15446654 | 1.000 | 0.287 / 0.386 s | — | 31 GB (du) |
  | edgekv_lazy lan_10g | 15446655 | 0.637 | 0.478 / 0.672 s | 0 / 152 / 0 | 4 KB; link_counters 0 B up, 0 B down |
  | lru (no link) | 15446649 | 0.609 | 0.555 / 0.687 s | — | — |
  | cpu_lru | 15446650 | 0.611 | 0.475 / 0.665 s | — | — |
  | tiering_lru lan_10g | 15446651 | 1.000 | 0.738 / 0.881 s | — | 31 GB |
  Reading: the pre-registered lan_10g control behaves exactly as the tables say it should on an H200 — every stall
  verdict is DROP (152 drops, 0 write-backs, 0 JIT, 0 bytes on the link; gate replay 71/71 agree), so EdgeKV at
  10 GbE collapses to "GPU + CPU staging under declared-need eviction": TTFT matches cpu_lru (0.478 vs 0.475 s),
  beats lru by 0.08 s and tiering_lru by 0.26 s while moving nothing across the link that the write-through arm
  paid 31 GB for. Cached/expected 0.637 vs cpu_lru 0.611: the declared-need order keeps slightly more of the
  right prefixes in staging than LRU does. tiering_lru's own link axis is now complete: 0.738 / 0.417 / 0.336 /
  0.287 s at 10 / 25 / 40 / 100 GbE — flattening past 40 GbE as the per-return fetch becomes RTT- and
  CPU→GPU-bound rather than link-bound. Next cells pending: edgekv_lazy lan_25g/40g/100g (15446656–58), where
  write-backs must appear and the TTFT must approach tiering_lru's with a fraction of its bytes.

- 2026-11-12 (E6, grid progress 9/30). edgekv_lazy lan_25g (15446656) and lan_40g (15446657) completed, rc 0, 80/72/55
  each; gate replay 71/71 and 69/69 agree. Side by side with the write-through arm on the same links (sim, H200):
  | arm | job | cached/expected | reusable TTFT p50 / mean | fully placed | write-backs / drops / jit fired / skipped | link GiB up / down |
  |---|---|---|---|---|---|---|
  | tiering_lru lan_25g | 15446652 | 1.000 | 0.417 / 0.528 s | 55/55 | — | 31 GB (du) / n.a. |
  | **edgekv_lazy lan_25g** | 15446656 | 0.713 | **0.362** / 0.582 s | 32/55 | 24 / 562 / 7 / 28 | **11.5** / 7.9 |
  | tiering_lru lan_40g | 15446653 | 1.000 | 0.336 / 0.448 s | 55/55 | — | 31 GB (du) / n.a. |
  | **edgekv_lazy lan_40g** | 15446657 | 0.890 | **0.206** / 0.493 s | 46/55 | 75 / 540 / 26 / 40 | 26.7 / 31.7 |
  Reading. (i) Where a return is fully placed EdgeKV is much faster than write-through: p50 0.165 s at 40 GbE and
  0.156 s at 25 GbE for the fully-placed returns, vs 0.336 / 0.417 s for tiering_lru, because the prefix is already
  in GPU/CPU at return time (JIT) instead of being pulled across the link on demand. (ii) The medians beat tiering
  (0.206 vs 0.336; 0.362 vs 0.417) and lru (0.555), but the means do not (0.493 vs 0.448 at 40 GbE) because 9/55 and
  23/55 reusable returns were under-placed and paid 0.5–2.4 s. (iii) Bytes: at 25 GbE EdgeKV wrote 11.5 GiB vs 31 GB
  (dropping what the tables said to drop: 34 prefix-level "recompute cheaper" verdicts + 504 sticky drops); at 40 GbE
  26.7 GiB vs 31 GB — nearly everything is preserve-eligible there, so the saving is small by construction.
  **Two miss modes, from the `return` placement records (`ready/pending/gone/first_gone`):**
  (a) *fetch still in flight at return* — 15/71 returns at 40 GbE, 12/71 at 25 GbE. Every `jit_fired → job_done down`
  pair shows the download landing at **2.0× the F estimate at 40 GbE** (e.g. 517 chunks / 1.77 GiB: F 0.38 s, actual
  0.76 s; all 15 pairs sit at 2.29–2.38 GiB/s effective vs the link's 4.66) and 1.7× at 25 GbE (1.73 GiB/s vs 2.9).
  The JIT fires at `t_return − F − backlog` with `jit_slack = 1.0`, so a 2× fetch always overshoots the return. The
  shaped link time itself is right (`transfer_s` = F); the extra is the server tier's *read path* — files on the node's
  `/tmp` xfs (`/dev/md127`) read back at ≈2.3 GiB/s through 4 reader threads, i.e. the emulated server's disk is slower
  than the emulated 25/40 GbE link. Testbed limitation, not a design result: in a deployment the server side is
  memory→NIC. Fix candidates for the follow-up sub-grid (after `src/` unfreezes): server root on `/dev/shm` (31 GB
  + 18 GB vLLM host RSS fits the 160 GB job), and/or an I/O floor term in F(n) plus a measured-overshoot slack
  (the ratio is stable, so an EMA of actual/F would have fixed it within two fetches).
  (b) *head of the prefix gone* — 10/71 returns at 40 GbE, 4/71 at 25 GbE: chunks early in the prefix (e.g. s1/4:
  chunks 5–62 of 500; s4/3: from chunk 4) are neither resident nor on the server, so vLLM's prefix match stops there
  and the 442 chunks that *were* fetched in time count for nothing (cached 320 of 32,000 tokens). No drop verdict is
  logged for s1 between returns 3 and 4, so these chunks left staging without an EdgeKV decision or were never stored.
  Open; hypothesis: GPU-prefix-hit chunks not re-stored GPU→CPU after an earlier drop, then evicted by vLLM's GPU LRU.
  Needs a per-key trace (log the first-gone key's last event at each return) — add once all cells have started.
  Both modes are *placement* losses; the stall gates and the cost ordering are confirmed (gate agreement 100%,
  byte savings where predicted). Still pending: edgekv_lazy lan_100g (15446658), the 4 proactive cells, 8 stagger600
  cells, 2 K4 cells (21 total).

- 2026-11-12 (E6, grid progress 11/30). edgekv_lazy lan_100g (15446658) and edgekv_proactive lan_10g (15446659)
  completed, rc 0, 80/72/55; gates 69/69 and 71/71 agree.
  | arm (sim, H200) | job | cached/expected | reusable TTFT p50 / mean | fully placed / fetch-pending / head-gone (of 71) | link GiB up / down |
  |---|---|---|---|---|---|
  | tiering_lru lan_100g | 15446654 | 1.000 | 0.287 / 0.386 s | 71 / 0 / 0 | 31 GB / n.a. |
  | edgekv_lazy lan_100g | 15446658 | 0.894 | **0.192** / 0.607 s | 45 / 17 / 9 | 28.5 / 33.1 |
  | edgekv_lazy lan_10g | 15446655 | 0.637 | 0.478 / 0.672 s | 34 / — / 0 | 0 / 0 |
  | edgekv_proactive lan_10g | 15446659 | 0.637 | 0.486 / 0.675 s | 33 / — / 0 | 0 / 0 |
  Reading. lan_100g confirms the disk-floor diagnosis of the 9/30 entry: the JIT download now lands at a median
  **4.2× F** (9 fetches, 2.75 GiB/s effective against an 11.6 GiB/s link) — the link term shrank, the read path did
  not, so the overshoot ratio grows with link speed exactly as a fixed I/O floor predicts. Fully-placed returns are
  the fastest of the grid (p50 0.192 s), but 26/71 returns still under-placed → mean 0.607 s vs tiering's 0.386.
  Proactive at 10 GbE = lazy at 10 GbE (both drop everything, 0 bytes; the mode only differs once something is
  preserve-eligible — 25/40/100g cells 15446660–62 pending). Outlier to re-check: the lan_100g launch wave (ordinal 1,
  8 prompts of 18–47k tokens at t=0) took 10.7 s p95 / 15.2 s max vs 6.3–6.8 s in every other cell (a 384-token
  launch request waited 12.4 s), i.e. the engine was blocked ~5 s longer at start; does not touch the reusable-return
  metrics (ordinal 1 has no expected prefix). Compare with the stagger600 cell before reading anything into it.

- 2026-11-12 (E6, grid progress 13/30). edgekv_proactive lan_25g (15446660) and lan_40g (15446661) completed, rc 0,
  80/72/55; gates 71/71 and 69/69 agree. **First cells where EdgeKV beats write-through on every return metric:**
  | arm (sim, H200) | job | cached/expected | reusable TTFT p50 / mean | fully placed (of 55) | head-gone returns | link GiB up |
  |---|---|---|---|---|---|---|
  | tiering_lru lan_25g | 15446652 | 1.000 | 0.417 / 0.528 s | 55 | 0 | 31 GB |
  | edgekv_lazy lan_25g | 15446656 | 0.713 | 0.362 / 0.582 s | 32 | 4 | 11.5 |
  | **edgekv_proactive lan_25g** | 15446660 | **0.963** | **0.188 / 0.373 s** | 51 | **0** | 25.5 |
  | tiering_lru lan_40g | 15446653 | 1.000 | 0.336 / 0.448 s | 55 | 0 | 31 GB |
  | edgekv_lazy lan_40g | 15446657 | 0.890 | 0.206 / 0.493 s | 46 | 10 | 26.7 |
  | **edgekv_proactive lan_40g** | 15446661 | **1.000** | **0.192 / 0.396 s** | **55** | **0** | 29.2 |
  Reading. (i) Proactive at 40 GbE places every reusable return (55/55, cached/expected 1.000 — same hit rate as
  write-through) and returns them in 0.192 s p50 / 0.396 s mean against tiering's 0.336 / 0.448: the prefix is back
  in GPU/CPU before the return instead of being pulled on demand. At 25 GbE: 0.188 / 0.373 vs 0.417 / 0.528, with
  18% fewer bytes on the link (25.5 vs 31 GiB) because the "recompute cheaper" prefixes are still dropped. (ii) The
  **head-gone mode is a lazy-mode artifact**: 0 occurrences in both proactive cells vs 4 and 10 in lazy. Proactive
  copies the whole declared prefix at stall start, so a server copy of the head exists whatever happens to the
  resident copies; lazy only writes back what is still in staging when pressure arrives, and chunks that were only
  ever on the GPU (prefix hits never re-stored) are lost when vLLM's GPU LRU takes them. That pins the open item of
  the 9/30 entry to the GPU→CPU store path, not to the policy. (iii) Fetch overshoot persists (median actual/F
  1.62× at 25 GbE, 2.00× at 40 GbE) but costs proactive little: the registry counts a chunk "pending" even when it is
  also still GPU-resident, and with the server copy made early the late fetch is mostly redundant. (iv) Launch-wave
  outlier recurs: ordinal-1 p95 9.7 s (25g) and 15.7 s (40g) vs 6.3–6.8 s in lru/cpu_lru/tiering. Now seen in the
  three cells with heavy link traffic during the launch prefill (lazy 100g, proactive 25/40g): the tier's 4 writer
  threads run inside the engine-core process (GIL + fs writes of 2 GB prefixes) while the scheduler is prefilling
  8 × 20–47k tokens. Design note for result.md: tier I/O belongs out of process. Pending: proactive lan_100g
  (15446662), 8 stagger600 cells, 2 K4 cells (17 total).

- 2026-11-12 (E6, grid progress 14/30; all 14 `sim` cells done). edgekv_proactive lan_100g (15446662) completed, rc 0,
  80/72/55; gates 69/69 agree; head-gone 0 (third proactive cell in a row).
  | arm (sim, H200, lan_100g) | job | cached/expected | reusable TTFT p50 / mean | fully placed | link GiB up |
  |---|---|---|---|---|---|
  | tiering_lru | 15446654 | 1.000 | 0.287 / **0.386 s** | 55/55 | 31 GB |
  | edgekv_lazy | 15446658 | 0.894 | 0.192 / 0.607 s | 45/55 | 28.5 |
  | edgekv_proactive | 15446662 | 0.967 | **0.190** / 0.448 s | 53/55 | 29.2 |
  Reading: at 100 GbE the on-demand fetch of write-through is itself cheap (0.287 s), so proactive's p50 lead shrinks
  to 0.1 s and the two under-placed returns (JIT overshoot median 4.2× F, the disk floor) cost it the mean. Summary of
  the complete `sim` half of the grid, reusable-return TTFT p50 / mean (s), 8 sessions × 10 requests, H200:
  | link | lru | cpu_lru | tiering_lru | edgekv_lazy | edgekv_proactive |
  |---|---|---|---|---|---|
  | lan_10g | 0.555 / 0.687 | 0.475 / 0.665 | 0.738 / 0.881 | 0.478 / 0.672 | 0.486 / 0.675 |
  | lan_25g | — | — | 0.417 / 0.528 | 0.362 / 0.582 | **0.188 / 0.373** |
  | lan_40g | — | — | 0.336 / 0.448 | 0.206 / 0.493 | **0.192 / 0.396** |
  | lan_100g | — | — | 0.287 / **0.386** | 0.192 / 0.607 | **0.190** / 0.448 |
  E5's claim in the real system: below the boundary (10 GbE on this GPU) EdgeKV drops everything and equals the best
  no-link arm while write-through is the worst arm; above it proactive EdgeKV is the fastest arm at the median on
  every link and on the mean at 25 and 40 GbE, using ≤ the bytes of write-through. The lazy mode is held back by two
  placement defects (fetch overshoot from the testbed's disk floor; head chunks never stored) — both diagnosed, fixes
  queued for after the grid. stagger600 half (15446663–67, 15446669–77; 14 cells) and K4 cells (15446678 lazy, 15446679 proactive, both lan_10g) pending;
  lru stagger600 running since 19:45 (3 h 30 limit).

- 2026-11-13 (E6, grid progress 15/30; first stagger600 cell). lru stagger600 (15446663): the workload completed
  (80 requests, 0 errors, `done rc=0` at 21:42:41) but Slurm marked the job **PREEMPTED** at 21:42:42 (embers QOS)
  and `run.json` came out 0 bytes — the only artefact lost; `requests.jsonl.gz`, `simdrive_summary.json`,
  `metrics_after.txt`, `server.log` are intact. `run.json` was reconstructed on 2026-11-13 from the job header in
  `slurm-15446663.out`, `server.log` and `manifest.json` (same layout as the sim cell's) and carries a
  `reconstructed` field saying so; it holds no measured value. Not resubmitted — the data are complete.
  | lru, H200, 8 GiB GPU KV | job | cached/expected | reusable TTFT p50 / mean | return TTFT p50 / p95 | launch p50 / max | wall |
  |---|---|---|---|---|---|---|
  | sim | 15446649 | 0.609 | 0.555 / 0.687 s | 0.619 / 6.29 s | ≈6 / 6.3 s | 3,380 s |
  | stagger600 | 15446663 | **0.910** | **0.163 / 0.362 s** | 0.181 / 2.59 s | 1.8 / 3.35 s | 6,900 s |
  Reading: with session starts 600 s apart the 8 sessions rarely overlap, the 8 GiB GPU cache holds most live
  prefixes, and stock vLLM already places 91% of the expected prefix tokens — stagger600 is the *low-pressure*
  half of the grid. The link arms have correspondingly little to gain there, so the stagger600 cells test "does
  EdgeKV stay out of the way when the GPU cache suffices" (write-backs should be rare, TTFT ≈ lru), not the headline.
  The headline comparison is the sim half (14/14 done, 2026-11-12 entry). cpu_lru stagger600 (15446664) running.

- 2026-11-13 (E6, grid progress 17/30). cpu_lru stagger600 (15446664) and tiering_lru lan_10g stagger600 (15446665)
  completed their workloads (80/72/55, rc 0) and were both recorded PREEMPTED, like 15446663. **Mechanics, now
  understood:** the `embers` QOS has `PreemptExemptTime = 1 h` and `GraceTime = 1 h` (`PreemptMode = CANCEL`). A
  stagger600 cell needs ≈1 h 57 min, so it becomes preemptible at +1:00, is preempted on the crowded gpu-h200 queue
  within minutes (extern step ended at +1:09, +1:09, +1:00 in the three cells), and then has 60 min of grace — enough
  to finish with 3–12 min to spare. The sim cells (58 min) never crossed the exempt hour. The preemption's one side
  effect: the node removes the job's `TMPDIR` at the signal, so bash cannot create its here-document temp file and the
  sbatch's `cat > run.json <<J` writes 0 bytes (`cannot create temp file for here-document` in the job output). The
  server tier root is `/tmp/edgekv_server_<job>` (not under TMPDIR), so the link tier's files were unaffected.
  `run.json` reconstructed for both cells as for 15446663 (same `reconstructed` field, no measured values). Follow-up
  for the sbatch (after the grid): write `run.json` with `printf`/python, not a heredoc. The remaining 11 stagger600
  cells run the same way with the same ~3–12 min margin; the two K4 cells are sim-length and exempt.
  | arm, stagger600, H200 | job | cached/expected | reusable TTFT p50 / mean | server tier |
  |---|---|---|---|---|
  | lru | 15446663 | 0.910 | 0.163 / 0.362 s | — |
  | cpu_lru | 15446664 | 0.910 | 0.150 / 0.281 s | — |
  | tiering_lru lan_10g | 15446665 | 0.949 | 0.161 / 0.316 s | not recorded (the epilogue `du` line is missing from this job's output; stock manager writes no link_counters) |
  Reading: low pressure, as predicted in the 15/30 entry — all three arms within 13 ms at the median; cpu_lru's
  cheaper misses give it the best mean. tiering_lru at 10 GbE is no longer the worst arm here (0.161 vs 0.738 s under
  sim): with little contention most returns hit the GPU cache directly and the 10 GbE fetch is only paid for the 4%
  it adds — while still writing every chunk through to the link for that 4% (≈31 GB in each sim-schedule tiering cell; not captured here).

- 2026-11-15 (E6, **grid complete: 30/30 ran, all rc 0, 80 requests each; gate replay agrees in every EdgeKV cell**
  (10 new cells: 72/72 ×8, 69/69 ×2)). Full table: `results/raw/pace/runner/e6_grid_table_2026-11-15.md`. The 11
  stagger600 cells 15446666–77 were all recorded PREEMPTED like 15446663–65 (mechanics in the 2026-11-13 entry) and all
  finished inside the grace hour; `run.json` was 0 bytes in each (heredoc/TMPDIR) and reconstructed with the same
  `reconstructed` provenance field. **But the preemption did more than empty run.json.** PACE gives each job a private
  `/tmp`; at the preemption signal (extern step end, +60 to +102 min) the node removes it, and with it the server tier
  root `/tmp/edgekv_server_<job>`. From that moment every store and load fails — `server.log`: `[thread_pool.py:181]
  Job N block I/O failed: [Errno 2] No such file or directory: '/tmp/edgekv_server_<job>/...'` — first failure at
  +59.5 … +87.5 min in each cell, matching its extern-step end. Consequences:
  * The 10 stagger600 cells that use the link — tiering_lru ×4 (15446665–67, 69) and edgekv_lazy / edgekv_proactive
    at lan_25g/40g/100g (15446671–73, 75–77) — **ran with no server tier for their second half and are not valid
    link-arm measurements.** Their first-hour numbers are intact in `decisions.jsonl` / `requests.jsonl.gz` and can be
    read as a truncated run, but the table rows must not be cited as stagger600 results. The 4 no-link stagger600 cells
    (lru 15446663, cpu_lru 15446664, edgekv_lazy/proactive lan_10g 15446670/74 — both drop everything at 10 GbE and
    never touched the link: 0 jobs) are valid. The 14 sim cells (58 min, under the exempt hour) and the 2 K4 cells
    (16 min) are valid.
  * **EdgeKV defect (f), exposed by the dead tier:** a failed write-back releases the hold but leaves the chunk in
    staging without a server copy; the headroom pass re-judges it 0.1 s later (`_last_pass` throttle), gets WRITEBACK
    again, resubmits, fails again — a 10 Hz loop per victim batch for the rest of the run: 9,691 / 21,254 / 6,491 /
    9,127 / 10,525 failed jobs in the five affected EdgeKV cells (one session alone 11,001). The `link_counters.json`
    "bytes up" counts link reservations, not completed transfers, so those cells report 1.1–3.6 TiB "up" that never
    existed. Fix: on `job_failed` mark the batch decided (DROP, "store failed") for the rest of the stall, trip a
    tier-level breaker after consecutive failures so `victim_action` returns DROP ("server tier unavailable") instead
    of WRITEBACK, and count link bytes on completion only. Tests to add on the CPU harness. `src/` is unfrozen (every
    grid job has started), so this and the deferred items (tier counter self-write, per-key head-gone trace, sbatch
    `run.json` via python not heredoc) go in now.
  * The K4 sensitivity cells (lan_10g, K=4 → link effectively 40 GbE, stalls compressed 4×) came out as the
    `link_scaled_by_K` label predicts: **edgekv_proactive K4 0.190 / 0.342 s, cached/expected 1.000, 55/55 placed** —
    the same numbers as edgekv_proactive lan_40g at K=1 (0.192 / 0.396, 1.000, 55/55); edgekv_lazy K4 0.393 / 0.924 s,
    0.949 — the lazy mode's fetch-overshoot miss costs 4× more wall time when the stall is 4× shorter.
  | sim, H200, reusable TTFT p50 / mean (s) | lru | cpu_lru | tiering_lru | edgekv_lazy | edgekv_proactive |
  |---|---|---|---|---|---|
  | lan_10g | 0.555 / 0.687 | 0.475 / 0.665 | 0.738 / 0.881 | 0.478 / 0.672 | 0.486 / 0.675 |
  | lan_25g | — | — | 0.417 / 0.528 | 0.362 / 0.582 | **0.188 / 0.373** |
  | lan_40g | — | — | 0.336 / 0.448 | 0.206 / 0.493 | **0.192 / 0.396** |
  | lan_100g | — | — | 0.287 / 0.386 | 0.192 / 0.607 | 0.190 / 0.448 |
  | lan_10g, K=4 (≈40 GbE) | — | — | — | 0.393 / 0.924 | **0.190 / 0.342** |
  | stagger600 (valid cells only) | 0.163 / 0.362 | 0.150 / 0.281 | invalid (tier lost at +1 h) | lan_10g: 0.175 / 0.325 | lan_10g: 0.170 / 0.303 |
  **Rerun needed for the 10 stagger600 link cells.** They cannot finish inside the embers exempt hour (≈1 h 57 each).
  Options: (a) `--qos=inferno` (the account has it; not preemptible; charges credits — ~20 H200-hours for 10 cells);
  (b) a server root that survives the preemption signal (not under the job's private `/tmp`; candidates `/dev/shm` if
  it is not per-job, or scratch — the latter is slow for many small files) — needs a probe job; (c) a shorter schedule
  variant (stagger300) that fits under 1 h, which changes the pre-registered axis. Decision is dax's (credits);
  recommendation: (b) probe first (one 5-min job), then (a) for the 10 cells if (b) finds no safe root.

- 2026-11-15 (E6, follow-ups after the grid). (1) Probe job 15708605 (cpu-small, 2 s): PACE runs Slurm
  `job_container/tmpfs` — inside a job `/tmp` is a private bind mount of `/scratch/<job>/.<job>/_tmp` and `/dev/shm`
  a private tmpfs (94 GB); both belong to the job container and are torn down with it at the preemption signal. So
  **no node-local server root survives an embers preemption**; the 10 stagger600 link cells can only be rerun under
  `--qos=inferno` (no preemption) or with the server tier on network storage (changes the testbed's I/O floor;
  not recommended). (2) Fix (f) implemented in `src/edgekv/vllm_ext/`: `LinkShapedFsTier` counts `completed_bytes`
  and `failed_jobs` per direction (the shaper's `bytes` stay as reservations), opens a breaker (`broken`) after
  `break_after=3` consecutive failed jobs, and rewrites `link_counters.json` every 10 s itself (the stock tiering
  manager never called `write_counters`, so tiering_lru cells had none); `gates.stall_decision/victim_action` take
  `server_available` and answer DROP_MARK/DROP "server tier unavailable" when the breaker is open; the manager
  drop-marks a session whose write-back failed (no re-judging of the same chunks this stall), skips JIT and
  proactive offload while broken, and records each chunk's last event so the `return` record names what happened to
  the first hole (`first_gone_last`: stored / verdict:… / writeback_submitted / on_server / store_failed / promoted
  / never stored). `simdrive_report` prefers `completed_bytes` and adds `failed_jobs`. (3) sbatch: `run.json` via
  printf (no heredoc), `SERVER_ROOT` overridable, server-root mount / QOS / Slurm state recorded in run.json.
  (4) Tests: `test_failed_writeback_is_not_retried_and_breaker_opens` + a `first_gone_last` assertion in the campus
  drop test; job 15708940 (cpu-small, vllm env) running the suite.
  Test job 15708940 failed before running anything: `--timeout=600` is not a pytest option in the vllm env
  (pytest-timeout not installed), rc 4. Resubmitted without the flag (next entry).
  Test job 15709138 (cpu-small, 65 s): the 7 existing plugin tests pass with fix (f) in place; the new
  `test_failed_writeback_is_not_retried_and_breaker_opens` failed its own setup — `rmtree` of the server root is undone
  by the fs tier's mkdir on the next store, so the write-back succeeded. Failure injection changed to "root replaced
  by a file"; resubmitted.
  Test job 15709211: 7/8 pass; the new test's first half now passes (store fails with ENOTDIR, `job_failed` logged,
  session drop-marked, no re-submission over ten headroom passes, counters: 1 failed job, 0 completed bytes), but the
  second failed job had not been released by the shaper at the moment of the assertion (1 == 2). Test now steps until
  the second failure is counted. Resubmitted as 15709305.
  Test job 15709305: **8/8 plugin tests pass** in the vllm env (fix (f) + `first_gone_last`), 32 s.
- 2026-11-15 (E6, validation cells for fix (f)). Submitted `ekv3_edgekv_lazy_lan_40g_sim` and
  `ekv3_edgekv_proactive_lan_40g_sim` (ids appended to `e6_grid_submit_2026-11-10.txt`): same configuration as grid
  cells 15446657 / 15446661, with the post-grid `src/` (breaker, completed-byte counters, periodic counter write,
  drop-mark on failed write-back, `first_gone_last` in the `return` records) and the printf `run.json`. Purpose:
  (i) regression — the reusable-return numbers should reproduce 0.206 / 0.493 s (lazy) and 0.192 / 0.396 s (proactive)
  within run-to-run noise; (ii) the `first_gone_last` field on the lazy cell's head-gone returns names the mechanism;
  (iii) `link_counters.json` now has `completed_bytes`/`failed_jobs` (expect 0 failed). Sim cells finish in ~58 min,
  under the embers exempt hour.
- 2026-11-16 (E6, validation cell 15709394 `ekv3_edgekv_lazy_lan_40g_sim` landed; 15709395 cancelled). The lazy cell
  ran 58 min on embers (`slurm_state_at_end=RUNNING`, server root present at end, 0 failed jobs, breaker closed,
  `completed_bytes` 28.1 GiB up / 34.0 GiB down = reservations, i.e. nothing phantom). **(i) Regression holds:**
  reusable-return TTFT p50 / mean 0.203 / 0.466 s vs 0.206 / 0.493 s in grid cell 15446657; cached/expected 0.927 vs
  0.890; 73 write-backs, 28 JIT fired / 39 skipped; gate agreement 69/69. Launch-wave p95 6.9 s (grid 6.75 s).
  **(ii) `first_gone_last` names the mechanism — and it is not the one result.md §5.2 claimed.** Of the 6
  under-placed reusable returns, 1 is a head drop by verdict (s5/4: whole-prefix DROP at the first pressure event
  because the F estimate carried a 0.43 s *current* download backlog although the return was 6 min away; TTFT 1.41 s
  ≈ R) and **5 are mid-prefix holes whose first missing chunk's last event is "stored"**: the chunk was in staging and
  left it without any EdgeKV verdict (no drop/release/hold/write-back logged for it). In every one of the 6 the
  server's `cached_tokens` equals `first_gone × 64` exactly — vLLM's prefix match stops at the hole, and the 274–607
  chunks fetched behind it count for nothing. Re-checking the grid's `return` records the same way: lazy 40g 9/9
  under-placed returns bounded by the first hole (2 head, 7 mid), lazy 100g 8/10, lazy 25g 19/23; proactive 25/40/100g
  2/4, 0/0, 0/2 (the proactive partials are pending-only = the late fetch). So the "JIT fetch lands late / disk floor"
  story explains proactive's few misses and 0–3 lazy returns per cell; **the lazy means are dominated by holes.**
  Root cause (code reading, `src/edgekv/vllm_ext/policy.py::evict`): the verdict loop asked the manager about the n
  latest-need candidates, held the preserve-eligible ones, drew replacements from the heap and asked again — **capped
  at 8 rounds, after which it evicted whatever was ranked, judged or not.** Under a 600-chunk store burst with 6–8
  stalled preserve-eligible sessions the cap is routinely hit, and the unjudged victims are exactly chunks with no
  server copy. Proactive is immune because its chunks are on the server before pressure (any eviction is harmless);
  it explains why "head-gone"/holes were lazy-only. Fix (g): the loop runs until a round holds nothing or fewer than
  n candidates remain (then the store is refused, as before); it terminates because every round moves ≥ 1 chunk into
  `hold`. New counter `policy_verdict_rounds_max`. Test
  `test_eviction_never_takes_an_unjudged_chunk_after_many_hold_rounds` (n = 1, ten held sessions ahead of one
  droppable chunk → 11 rounds, only the judged chunk leaves). Follow-up (h), not fixed: the F term in
  `victim_action`/`stall_decision` should use the backlog expected at fetch time (≈ max(0, backlog_now −
  (t_return − now))), not the instantaneous one (1 return here, 15446657 s5/4 likewise).
  Operational: **15709395 (`ekv3_edgekv_proactive_lan_40g_sim`) cancelled while pending** (queue position 16 of
  498) so `src/` could change — a pending job snapshots `src/` at start. Both 40g sim cells will be resubmitted with
  (f)+(g) as `ekv4_*` once the plugin tests pass. Test job 15719880 (cpu-small, `pytest tests/vllm_ext`) submitted.
  Report additions pending in `experiments/E6-edgekv-vllm/result.md` §5.2/§6/§7/§9.
- 2026-11-16 (E6, fix (g) tests + `ekv4` cells). Test job 15719880 (cpu-small, vllm env, 60 s): **9/9 plugin tests
  pass** incl. `test_eviction_never_takes_an_unjudged_chunk_after_many_hold_rounds` (11 verdict rounds; the old test
  `test_burst_eviction_holds_...` still refuses the store when every candidate is held). Submitted via
  `SUBMIT=1 PREFIX=ekv4 SCHEDULES=sim ARMS="edgekv_lazy edgekv_proactive" LINKS=lan_40g K4=0 e6_grid.sh` (embers,
  2 h limit, cells run ~58 min): `ekv4_edgekv_lazy_lan_40g_sim -> 15719910`, `ekv4_edgekv_proactive_lan_40g_sim ->
  15719911` (appended to `e6_grid_submit_2026-11-10.txt`). Purpose: (i) with the 8-round cap gone, the lazy cell's
  under-placed returns should fall from 6–9 to the late-fetch residue (0–3) and `first_gone_last` should no longer
  read "stored"; prediction from 15709394: lazy mean ≈ 0.39 s, p50 unchanged ≈ 0.20 s; (ii) the proactive cell is
  the (f)+(g) regression of 15446661 (0.192 / 0.396 s, 55/55 placed) — (g) should change nothing there;
  (iii) `policy_verdict_rounds_max` and `policy_store_refused` in `edgekv_counters.json` say how often the cap would
  have been hit and whether the longer loop refuses stores. If (i) fails, the cap was not the sole hole source and
  the `_judge` skip paths (`_decided`, in-flight keys) are next.
- 2026-11-16 (E6, `ekv4_edgekv_lazy_lan_40g_sim` 15719910 landed, fixes (f)+(g)). Slurm shows PREEMPTED at 1:00:16,
  but simdrive finished (`done rc=0` at 10:14:55, 60 min after start; 80/80 rows; run.json `slurm_state_at_end=RUNNING`,
  server root present) — the embers signal landed in the cleanup; data complete and valid. Node atl1-1-02-014-2-0.
  **(g) did what it was built for:** `policy_verdict_rounds_max` = **624** (the old cap was 8, so the cap was being hit
  by a wide margin), `policy_store_refused` 0, and **no return has a "stored" hole any more** — all 6 returns with a
  missing chunk read `first_gone_last = verdict:drop`. Drops 675 → 262, write-backs 71, cached/expected 0.927 → **0.954**,
  under-placed reusable returns 6 → 5, gate agreement 69/69, 0 failed jobs. The 5 remaining under-placed returns:
  s7/5 tail drop (fine, cached 283/298 chunks); **s3/2 head drop by an inconsistent two-batch verdict** — 262 chunks
  were held for write-back, then the next 31-chunk batch of the same prefix was priced under an upload backlog spike,
  judged "recompute cheaper", DROP + drop-mark; the held 262 were written back anyway (`_flush_writebacks` ignores
  the mark) and JIT-fetched for nothing (cached 0/18752, TTFT 1.05 s); **s7/7, s3/5, s7/8: holes from drops attributed
  to another session** — `similar`-pool sessions share prefixes, `_session_of` judges a shared chunk as the
  earliest-needing holder's, and a "session finished" / "recompute cheaper" DROP for that holder removes it for the
  others (s7/8: 66 chunks dropped as s2/s3 "session finished" → cached 0/25472). Two new defects, not fixed:
  (i) whole-prefix verdicts must be consistent within a stall (a DROP after holds should either be refused or cancel
  the holds; a transient backlog must not flip a prefix already being preserved); (j) shared chunks must be judged by
  ALL holders (drop only if no holder wants it; "session finished" is not a reason while another live session holds
  the chunk).
  **But TTFT got worse, uniformly:** reusable p50/mean **0.275 / 0.512 s** (15709394: 0.203 / 0.466; grid 0.206 /
  0.493). Fully placed returns 50, mean 0.483 vs 0.385; returns with nothing pending p50 0.225 vs 0.157; 150–449-chunk
  prefixes entirely ready in staging 0.151–0.167 vs 0.093–0.106 s; launches (no prefix) p50 0.37 vs 0.25; non-reusable
  returns 1.275 vs 1.201. GPU prefix-cache hit tokens identical in all three lazy runs (1.018144e6 — vLLM's GPU LRU is
  deterministic on this workload), CPU→GPU load bytes 32.8 vs 30.3 GB (more found in staging, as intended). The
  connector's async lookup delay histogram shifted: requests with lookup ≤ 5 ms 7 vs 41 of 78, mass moved to 5–50 ms.
  So the shift is a per-request overhead on every request class, not a placement effect. Candidates: (1) the node
  (014-2-0; all sim cells report /tmp on /dev/md127 28T, so not a different disk class; 100g cells on 014-9-0 were
  normal); (2) the uncapped verdict loop holding `manager.lock` longer (verdict-event clusters: max 1.24 s, sum 5.6 s —
  vs 1.14 s / 6.6 s in 15709394, so the logged work is not larger; unlogged rounds are). Submitted a same-source
  repeat `ekv4b_edgekv_lazy_lan_40g_sim` (ids in `e6_grid_submit_2026-11-10.txt`) — if it lands on another node and
  the +60–120 ms persists, it is the code; the pending proactive cell 15719911 (few holds → few rounds) is the second
  discriminator. The lazy TTFT numbers of this cell are NOT citeable until this is resolved.

- **2026-11-16 (later) — E6 `ekv4_edgekv_proactive_lan_40g_sim` 15719911 landed (fixes (f)+(g), node atl1-1-03-020-18-0,
  COMPLETED 58:36, `done rc=0`, 80/80 rows, 0 errors, 0 failed jobs, breaker closed, gate agreement 70/70).**
  Comparison script: scratchpad `cell_compare.py` + `paired.py` (per-(session, ordinal) TTFT diff against the grid
  twin 15446661, same workload/seed). Headline: reusable-return TTFT p50/mean **0.180 / 0.396 s** vs grid proactive
  0.192 / 0.396; paired diff on the 53 reusable returns with identical `cached_tokens`: median **−5 ms**, mean +12 ms —
  **no TTFT shift in the proactive cell.** `policy_verdict_rounds_max` = 366 (so the uncapped loop ran long here too,
  though with 380 holds vs 2007 in the lazy cell), returns with lookup ≤ 5 ms 39 vs 46 of 78 (lazy ekv4: 7 vs 41).
  Launches: paired median +77 ms but mean −21 ms (launches overlap one another and are noisy); ordinal-1 non-reusable
  requests were 2–7 s *faster* than in the grid (mean −1.8 s; the §5.4 launch-wave effect, which depends on how much
  early write-back traffic coincides with the first prefill). Nodes: all four cells compared (020-18-0, 012-2-0, 014-2-0,
  012-23-0) are the same class (Emerald Rapids 8562Y+, 64 cores, 2 TB, H200-HGX ×8); co-tenant load at run time is
  not recorded, so "node" cannot be ruled in or out post hoc. Verdict so far: (g) itself does not cost TTFT in
  proactive mode; the lazy shift is either lazy-specific (5× more holds → longer lock-held loops, defect candidate) or
  the node. `ekv4b` 15732713 (same source, lazy) is still PENDING and remains the decider.
  **New defect (k), found via the one whole-prefix miss of this cell (s1/2: cached 0 of 47,168, TTFT 2.06 vs 0.77 s):**
  the registry's `st.keys` is set only in `on_request_finished`, so while a request is *active* the whole-prefix verdict
  prices the *previous* request's prefix. s1/1 (47k tokens) was prefilling; its ordinal-0 chunks (6) were evicted,
  `victim_action` priced "prefix_chunks = 6" (R = 0.011 s) under an upload backlog (U_loaded 0.034 s) → DROP; and since
  `prefix_chunks == len(st.keys)` the sticky mark (fix (e)) was set *during the active request* and is only cleared in
  `on_request_start`, so it survived into the stall that began 2.5 s later: the stall gate said `retain_no_pressure`
  (R 1.87 s vs U+F 1.08 s → preserve-eligible) but all 737 chunks were then evicted as "drop-marked". In the grid twin
  the same 6-chunk verdict ran with U unloaded (0.0049 s) → hold; so it is a timing race on link backlog. Three more
  stale-prefix verdicts in this cell (s7/2 prefix 6, s2/1 and s2/3 prefix 40; s2/2 cached 0 of 2,560) with minor
  effect. Fix (not applied — `src/` frozen while 15732713 is pending): (1) never set `drop_marked` while the session
  is ACTIVE (the mark belongs to a stall), and (2) register the active request's keys before judging — either via the
  policy's `insert(key, chunk, req_context)` hook extending `st.keys` or by having `_judge` treat an ACTIVE session's
  chunks as "needed now" (need_at = now already does this for ranking, but `victim_action` prices by prefix size).
  Related to (i) (verdict consistency within a stall) — both say the sticky mark needs a stall-scoped lifecycle.
  Both ekv4 cells' trace data are valid for the hole/defect analysis; the proactive (g) numbers reproduce the grid's
  proactive row (0.18/0.40 vs 0.19/0.40) and are citeable as a replication. §5.2/§9 of result.md updated.

- **2026-11-16 (evening) — E6 `ekv4b_edgekv_lazy_lan_40g_sim` 15732713 landed (same source as 15719910, fixes (f)+(g);
  node atl1-1-02-012-23-0 = the node of the fix-(f) validation cell 15709394; COMPLETED 58:02, `done rc=0`, 80/80 rows,
  0 errors, 0 failed jobs, breaker closed, gates 69/69).** Reusable-return TTFT p50/mean **0.187 / 0.474 s**
  (15719910 on 014-2-0: 0.275 / 0.512; 15709394 same node, no (g): 0.203 / 0.466; grid 0.206 / 0.493).
  Paired per request (`paired.py`): vs 15709394 (same node, code differs only by (g)) the 46 reusable returns with
  identical `cached_tokens` differ by a median of **−1 ms** (mean −4 ms), launches +77 ms median; vs 15719910 (same
  code, other node) −85 ms median on the same class. Lookup-delay ≤ 5 ms: 46 of 77 (15709394: 41; 15719910: 7).
  `policy_verdict_rounds_max` = 624 again (deterministic), holds 3912, drops 695 → **the +60–120 ms of 15719910 was
  the node (or its co-tenants at run time), not fix (g).** The (g) lazy numbers are citeable from this cell.
  Placement: cached/expected **0.948** (grid 0.927), no "stored" holes (fix (g) confirmed twice), 52/55 reusable
  returns fully placed (mean 0.408 s — the §5.2 "≈0.39 s if the holes close" prediction holds for the placed returns);
  the mean 0.474 is carried by 3 under-placed returns averaging 1.6 s: **s6/5** (64 chunks gone from position 175,
  TTFT 2.09 s) = defect (j) confirmed in-window — s2's final request made s2 FINISHED and `_judge` dropped the shared
  `similar`-pool chunks one at a time as "session finished" at the same instant s6 was holding its own 1-chunk
  batches (prefix 737, R 1.87 s vs U+F 0.79 s); **s3/5** (ready 155, pending 344, gone 0, TTFT 1.14 s) = mechanism 2,
  the late JIT fetch (344 chunks fired with 0.40 s lead against F̂ = 0.25 s; the disk-read floor); **s6/4** (39 chunks
  gone from position 239, TTFT 1.62 s, last note `verdict:drop`) has no drop event of any session between s6/2's and
  s6/4's returns, so the drop predates s6/3 — attribution left open (likely (j) via an earlier holder). Prediction check:
  the §9 expectation "lazy mean ≈ 0.39 s if the cap was the sole source of holes" is NOT met (0.474): the cap was the
  sole source of the *unjudged* holes, but judged drops from (i)/(j)/(k) and the late-fetch floor remain. Lazy still
  loses to proactive (0.180 / 0.396) on the mean at this link, as the grid said, now for identified reasons.
  Scratchpad tools used: `cell_compare.py`, `paired.py` (session scratchpad; not in the repo). Submit map
  `e6_grid_submit_2026-11-10.txt` already lists this cell. result.md §5.2/§6/§9 and README updated. `src/` is now
  unfrozen (no E6 job queued).

- **2026-11-16 (night) — E6 fixes (i)/(j)/(k) implemented together; CPU-node tests; inferno stagger600 reruns submitted.**
  Code (`src/edgekv/vllm_ext/`): `sessions.py` — `SessionState.preserve_marked` (stall-scoped twin of `drop_marked`,
  both reset at `on_request_start`), `SessionRegistry.owners` reverse index kept by `set_keys()`; `policy.py` records
  prefixes through `set_keys`; `gates.victim_action(..., prefix_hint=)` prices an ACTIVE session's prefix as
  `max(len(st.keys), prompt chunks)` and reports `whole_prefix`; `manager.py` — `_session_of` judges a chunk for the
  union of the policy's holders and the registry's owners, preferring a live preserving holder > unmarked > drop-marked
  > finished (fix j); `_judge` honours `preserve_marked` (later batches of a preserved prefix are WRITEBACK/RELEASE,
  never re-priced — fix i), sets either mark only when the session is STALLED and the verdict covered the whole prefix
  (fix k), and `_cancel_holds` releases pending holds + decides DROP when a session becomes drop-marked (stall gate,
  verdict, or failed write-back; new event `hold_cancelled`); `_flush_writebacks` skips drop-marked sessions.
  Tests (`tests/vllm_ext/test_plugin_cpu.py`, 4 new): `test_whole_prefix_writeback_verdict_sticks_for_the_stall`,
  `test_drop_mark_cancels_holds_taken_earlier`, `test_active_request_is_priced_on_its_current_prompt_and_never_drop_marked`,
  `test_shared_chunk_is_judged_for_its_live_holder_not_the_finished_one`. Job 15761421 (cpu-small): 12 passed, 1 FAILED —
  the (j) test's setup, not the code: the harness's `request()` never calls `prepare_load` for HITs, so B's finish
  recorded no keys (in vLLM 0.33 `prepare_load` is what records reused keys for `on_request_finished`); test now
  does lookup → `prepare_load` → `complete_load`. Job 15761464: **13 passed** (54.7 s). Pure tests 20/20 in .venv.
  Masih's branch surveyed the same evening (notes in memory; integration plan discussed with dax): his delta applies
  to `t4-throughput` with 0 conflicts; his vLLM fork is a submodule commit not on upstream.
  **Submitted (snapshot = (f)+(g)+(i)+(j)+(k)), map `e6_grid_submit_2026-11-10.txt` "ekv5":** the 10 invalid stagger600
  link cells on `--qos=inferno` (dax approved 2026-11-16; gts-ag117 balance 155.69 before): 15761556–15761559
  (`tiering_lru` 10/25/40/100g), 15761560–15761562 (`edgekv_lazy` 25/40/100g), 15761563–15761565 (`edgekv_proactive`
  25/40/100g), 3 h 30 limit each (~2 h expected; inferno is not preempted so the server root survives); plus
  `ekv5_edgekv_lazy_lan_40g_sim` 15761566 on embers. Predictions, written before any lands: (1) stagger600 link cells
  complete with 0 failed jobs and the server root present at the end; (2) at stagger600 the arms stay within ~25 ms of
  lru at the median (low pressure, §5.3) with EdgeKV's link traffic > 0 only at 25g+; (3) the lazy sim cell: cached/expected
  ≥ 0.95, no `verdict:drop` hole attributed to another session's "session finished", `hold_cancelled` > 0 only if a
  stall gate drop follows active-time holds, reusable mean closer to proactive's 0.396 than to 0.474 (the three (i)/(j)
  misses of 15732713 should not recur; the late-JIT miss can). Node and co-tenant noise is ±~10 ms on p50.

- **2026-11-16 (late) — Masih's branch surveyed and ported; E6 visuals; sibling worktree `edgekv-integrate`.**
  `origin/mahmed/t4-throughput` (8 commits, Oct 18 → Nov 10) holds a vLLM *fork* as submodule `vllm` @ 474fe5e (not on
  upstream; URL unknown) with `vllm/edgekv/{score,controller,profile,registry,connector}.py`, `--scheduling-policy edgekv`
  (score = expected_need_time − fetch_estimate; smallest runs first, largest preempted first) and `/edgekv/tool_*` HTTP
  endpoints; in-repo, the vLLM-free decorator `edgekv_client/` (31 tests pass), `SimulatedLinkBackend`, milestone 1–3
  scripts/runbook (simulated bytes only, run on a Mac with Qwen3-0.6B), and sim policies `residual_life_estimator`,
  `trace_profile*`. His branch carries rewritten copies of the October commits (merge-base 1a4d794), so `git merge`
  reports 14 phantom conflicts; his own delta (`git diff dac64e5 origin/mahmed/t4-throughput`, 50 files) applies to
  `t4-throughput` with 0 conflicts; combined suite 176 passed, 2 failures = submodule paths in a bare worktree.
  Branch **`integrate-masih`** created in worktree `../edgekv-integrate` (dax's call): 8848565 ports his delta minus the
  unreachable submodule entry (co-authored), 2nd commit adds `edgekv_client/kv_transfer.py` — `edgekv_kv_transfer_params()`
  (the plugin's request contract; declared wait = explicit > EMA of completed waits > `default_wait_s`) and
  `DeclarationSink` (tool_start → one-token control completion with `declare: true`); 4 new tests, 27/27 in the package.
  Server side of `declare` NOT written (src frozen by the ekv5 jobs; the manager would treat the control request as a new
  request) — next code item, with the GPU-side order from his `score.py` once the fork URL is known.
  Visuals: dashboard artifact "E6 Grid Cells" (https://claude.ai/artifact/54fhYyswxqfvSWCmPMBTgB) from the 34 cells
  (`simdrive_report table --json` + per-return rows of the nine 40 GbE sim cells); five charts + the full cell table;
  stagger600 link cells flagged invalid. Source JSONs are attached to the artifact (anyone who can open it can read them).

- **2026-11-17 — E6 remote KV tier (the "server" as a real service) built; first GPU smoke submitted.** dax (2026-11-16/17):
  "sounds good, let's tackle that asap". New files only (src/ frozen by the queued ekv5 jobs, which snapshot it at start;
  nothing queued imports these): `src/edgekv/kvproto.py` (wire protocol + blocking client, stdlib, frame = magic|op|n|
  entries; PUT/GET/HAS/STAT; `get_into` receives straight into a memoryview), `src/edgekv/kvserver.py` (ThreadingTCPServer,
  in-memory byte-capacity LRU with eviction/refusal counters, STAT + periodic stats file, `python -m edgekv.kvserver`),
  `src/edgekv/vllm_ext/remote_tier.py` (`RemoteKVTier(SecondaryTierManager)`: vLLM's DualQueueThreadPool + AsyncLookupManager,
  one TCP connection per I/O thread, zero-copy load into the staging slot, failed-load partial keep + `mark_miss`, breaker,
  link shaping on top of the real network or `link_profile=None` for the bare network; same manager-facing surface as
  LinkShapedFsTier). Scripts: `edgekv_vllm.sbatch` gained KV_TIER=fs|remote, KV_SERVER=local|host:port|<rendezvous file>
  (run.json records kv_tier/kv_server), `kvserver.sbatch` runs the service on its own cpu node and writes host:port to a
  rendezvous file. Tests: `tests/test_kvserver.py` 7/7 (.venv); `tests/vllm_ext/test_remote_tier.py` 4 tests — first two
  CPU runs failed on the TEST (15763600: my polling loop never called on_schedule_end, and vLLM's AsyncLookupManager drains
  worker results only on the first lookup after a flush, so the answer was never applied — the engine flushes every step;
  15763720-ish: a patch script that did not apply; 15763808 with the fix: **17/17**, incl. the 13 plugin tests).
  Lesson: anything that polls a tier's lookup must step on_schedule_end like the engine.
  Not yet possible without touching frozen src/: `manager.configure` still requires `isinstance(tier, LinkShapedFsTier)`,
  so the edgekv arms cannot use the remote tier until that becomes a duck-type check; the plugin side of the `declare`
  control request (sessions.parse_params flag; on_new_request -> reg.declare: re-set t_return from stall_start, re-run the
  stall gate, re-arm JIT, never on_request_start; on_request_finished and the policy ignore declare contexts) waits too.
  **Submitted** `ekv6r_tiering_lru_lan_40g_sim` -> 15763842 (embers, 2 h): vLLM's stock tiering spec with the remote tier,
  service as a separate process on the same node (localhost TCP), 64 GiB capacity, lan_40g shaping, sim schedule.
  Predictions: (1) the run completes with 0 failed jobs and `link_counters.json` shows completed_bytes up ≈ the fs cell's
  28-29 GiB and a `server` block with n_keys > 0 and evictions 0 (64 GiB > the ~30 GiB written); (2) reusable-return TTFT
  within ±30 ms of the fs tiering cell at 40 GbE (0.336 / 0.34 s p50) — the shaper, not the transport, sets completion
  time; (3) `transfer_s` per direction well under the shaped time (localhost is tens of Gb/s); if (2) fails, the
  difference is the serialisation/GIL cost of the write-through cascade in the engine-core process, which is a finding.

---

## 2026-11-18 — malhar (Claude session) — integration — wire the E6 LabGen trace into the sweep

**Why.** `src/edgekv/traces/malhar_bridge.py` (on `mahmed/t4-throughput`) and the E6 LabGen
trace (on `mj/e6-larger-context`) were written against each other but have never been on the
same branch, and `tier_sweep --trace` had therefore never been run. The bridge's default path
was `data/malhar-trace/trace.json`, which does not exist in any branch: `data/` is gitignored.
Branch `mj/labgen-sweep-integration`, cut from `mahmed/t4-throughput`.

**What was done.** Cherry-picked `experiments/E6-larger-context/` and the two committed runs
(`results/e6/job_6425462_h100`, `job_6425463_a100`) onto the branch — *not* a merge of
`mj/e6-larger-context`, which conflicts in `engine.py`, `radix.py`, `tier_sweep.py` and
`predicted_reuse.py` and is Dax's call. Pointed `DEFAULT_TRACE` at the committed H100 run and
pinned all three files in `data/manifest.yaml` (`verify_data.sh`: 3 OK, 0 mismatched).

**Two defects found and fixed, both silent.**

1. *Regime double-retiming.* `one_cell` retimed every `--trace` cell onto a regime, redrawing
   each gap from one distribution. LabGen samples durations per STEP with real shared-instrument
   queueing, so this destroys the tool-name → duration correlation that `trace_profile_by_tool`,
   `residual_life_estimator` and every declared-duration arm depend on. The one unretimed branch
   was `--regime coding`, which would have filed a lab-timescale run under the label `coding`.
   Added a `native` regime (pass-through, default when `--trace` is set, refused without it) and
   made `coding` + `--trace` a hard error.
2. *Arrival-window override.* `--arrival-window` defaulted to 7200 s and was applied
   unconditionally, so `rescale_arrivals` replaced LabGen's generated exponential arrival stream
   with uniform-random starts on every run. `none` is now accepted and is the default under
   `--trace`; the rescale survives as an explicit sensitivity axis.

Both changes are additive: with no `--trace`, defaults and outputs are unchanged, so the T4
AgentX rows stay byte-reproducible. Six regression tests in
`tests/test_labgen_sweep_integration.py`. Suite: 154 passed, 3 pre-existing environmental
failures (missing AgentX data, missing `Uni-Lab-OS` submodule, missing `httpx`) that fail
identically on the unmodified branch.

**Smoke runs (validation only — scratch output, not results).** `edge_gpu`, `campus_wan_ice`,
seed 0, `native`, 12/48/120 sessions (>12 tiles the 12 sessions, so those are copies, not
samples), `jetson_orin_8g` and `rtx3090_24g`.

| sessions | device | lru_drop | return_aware_drop | `blocked` (RA) |
|---|---|---|---|---|
| 12 | both | 94.0 / 95.5 % | 94.4 / 95.5 % | 0 |
| 48 | jetson / 3090 | 39.3 / 79.1 % | 41.1 / **71.6** % | 413 / 74 |
| 120 | jetson / 3090 | 13.9 / 30.3 % | 17.7 / 33.1 % | 2,521 / 1,434 |

**Failures / notes — do not cite the table above.** At 12 sessions there is no memory pressure
at all and every policy is identical; the trace needs regenerating at `REQUESTS=120` before any
labgen policy comparison means anything. More important: `return_aware_drop` reports a large
`blocked` count (radix: "could not free space at all" — `select_victim` returned nothing) while
`lru_drop` reports zero, and at 48 sessions on the 3090 it *loses* 7.5 points to LRU. A policy
that cannot find a victim leaves its own blocks resident, which inflates its hit rate while the
blocks that could not be inserted are simply never cached, so the hit-rate column is not
comparable across these two policies. Needs Masih: either the policy genuinely deadlocks under
pressure when every leaf has a predicted return (LabGen declares one for every step, unlike
AgentX), or the eligibility path needs a fallback. Not diagnosed here.

---

## 2026-11-20 — malhar (Claude session) — E6 LabGen — generator options for pressure levels and bursts

**Why.** The 18 Nov integration showed the 12-request E6 trace never fills GPU memory, and that
policy comparisons at higher session counts rely on copying those 12 requests. Plan agreed with
the team on 19 Nov: regenerate on ICE with 120 distinct requests, 4 processes that share
instruments, three pressure levels, and optional bursts.

**What changed (branch `mj/labgen-sweep-integration`).** `labgen_large.py`: `--arrival-mode
random|batch|file`, `--fanout K` (K parallel calls after analyzer/plate-reader steps),
`--declared-sigma` (records `declared_duration_s` = the step's typical time × lognormal error),
`--call-time fixed|measured` (records `measured_llm_s`; `llm_latency_s` = the value the virtual
clock used), and `queue_wait_s` on every tool call. `run_e6.sbatch`: SEED, GAP_MIN, PROCESSES
(default: grignard_workup, recrystallization, two_step_synthesis, electrolyte_foundry),
ARRIVAL_MODE, FANOUT, DECLARED_SIGMA, CALL_TIME; REQUESTS 120, MAXCALLS 8000, 8 h. `base.py`:
`ToolCallContext.declared_duration_s` (optional, default None). `malhar_bridge.py` passes it.
All options default off: a default fake-mode run is identical to the old script on all 355 records
apart from the new fields. 3 tests added; suite 163 passed, same 3 environmental failures.

**Fake-mode checks (regex tokenizer, fake model — plumbing only, not results).** 120 requests,
GAP_MIN 15: ~3,500 calls (4,334 with FANOUT 3), so the old MAXCALLS 3000 would have truncated
every 120-request run. ~40 % of steps waited for an instrument with the 4-process shortlist.

**Finding worth checking on real traces.** `return_aware_drop` reported `blocked` = 0 on 120
*distinct* fake requests (Jetson and 3090, campus link), but 722 / 146 when 12 fake requests were
tiled to 120. Tiled copies start at exactly their originals' times with identical step times
(the bridge offsets block IDs, not times), so ten identical sessions arrive together. The 18 Nov
`blocked` counts (2,521 / 1,434) were all on tiled sessions, so they may be a tiling artefact
rather than a property of the policy. Not yet confirmed on a real-model trace.

**Failures / notes.** None of the fake runs failed. The sbatch was dry-run locally with the vLLM
server stubbed out; it has not yet run on ICE.

---

## 2026-11-20 — malhar (ICE runs) + Claude session — E6 LabGen — first 120-request traces

**Runs.** ICE A100, seed 0, 120 requests over the 4-process shortlist, random arrivals, gaps 60 /
15 / 3 min: jobs 7187173 / 7187174 / 7187175, each 3,497 calls, none truncated, real model
(`results/` in `~/experiments/E6-gpu-comparison-20261120-010146/a100` on ICE; not in git — trace
data). Batch-mode jobs 7202217–20 queued. vLLM's own KV pool in these runs: 20.76 GiB
(388,672 tokens). Code changes made on ICE and brought into the branch: `--batch-spread-min`
(and BATCH_MIN / BATCH_MAX / BATCH_SPREAD in the sbatch), and `replay_check.py`.

**Simulator check against the real vLLM cache (next step 5).** Each trace replayed through
`tier_sweep`, `server_only`, one tier sized to vLLM's 20.76 GiB pool, `lru_drop`; compared with the
`cached_prefix_tokens` vLLM reported during the run (which already includes vLLM's own evictions):

| gap | vLLM cached / input tokens | simulator hit rate | infinite cache |
|---|---|---|---|
| 60 | 88.93 % | 88.67 % | 95.35 % |
| 15 | 83.59 % | 83.35 % | 95.35 % |
| 3  | 84.22 % | 83.93 % | 95.35 % |

The simulator is 0.24–0.29 pt below vLLM at every level, consistent with its 64-token blocks
against vLLM's 16 (a partial block is never a hit). First validation of the simulator on LabGen,
and under real evictions rather than an empty-cache case.

**Pressure sweep (edge_gpu, campus link, seed 0, no tiling).** Hit rate, LRU → return-aware (drop):
Jetson Orin 74.8→77.5 / 73.9→76.3 / 73.2→76.5; RTX 3090 79.6→82.7 / 78.3→80.3 / 79.1→80.9;
Jetson AGX 95.35→95.29 / 90.9→92.1 / 89.4→91.1; A100 95.35 at every gap (no pressure).
`blocked` = 0 in every cell: the 18 Nov counts (2,521 / 1,434) came from tiled copies, which start
at the same instants with identical step times. return-aware still reads TRUE durations here.

**Failure / finding — the instruments are overloaded.** 91 / 94 / 95 % of step time is spent
waiting in an instrument queue; median experiment length 80 / 142 / 171 h (the 12-request E6
trace: ~9 h); runs last ~270 h at every gap. Four processes sharing single heatchill_1,
heatplat_1 and pump_1 cannot serve 120 experiments, so memory pressure is set by the instrument
backlog, not the start rate — which is why gaps 15 and 3 look alike (average live KV 19.7 / 28.8 /
31.5 GiB). The earlier resampled estimate (7 / 19 / 31 GiB) under-estimated gap 60 for the same
reason. Decide before citing: more instrument copies, fewer processes per instrument, or an
admission rule.

**Follow-up, same day — instrument copies.** Team choice (malhar): keep memory pressure coming from
sessions being online, not from instrument backlog, so add instrument copies. New
`--instrument-copies N` (sbatch `COPIES`, default 1; a step takes the copy that frees first). With
N=1 the trace is identical to before apart from the two wall-clock fields (`start_time`,
`measured_llm_s`). Fake-model sweep, 120 requests, shortlist, random arrivals, seed 0 (the fake
model reproduces the real traces' timing exactly at N=1; its KV is ~25% lower because fake replies
are shorter, so real GiB ≈ fake × 1.33):

| gap | copies for queue ≤ 3 % | live KV avg / peak (fake GiB) | peak live sessions |
|---|---|---|---|
| 60 | 4 | 3.1 / 6.6 | 15 |
| 15 | 12 | 8.4 / 15.6 | 37 |
| 3  | 24 | 15.8 / 31.4 | 96 |

At 24 copies all three gaps queue ≤ 3 %, so a single setting (COPIES=24) makes the start gap the
only thing setting pressure. 24 copies is not a realistic lab; it stands for "instruments are never
the bottleneck". Not yet run with the real model.

**Decision (malhar, same day):** E6 runs use 24 instrument copies. `run_e6.sbatch` now defaults to
COPIES=24; LabGen's own default stays 1 so earlier traces reproduce. LabGen admits every request at
its arrival time (no admission rule); with 24 copies queues are rare, so this seldom matters.

**ICE submission, same day.** ICE runs from a copied folder
(`~/experiments/E6-gpu-comparison-20261120-010146/a100`), not a git clone, so the copies change was
applied there by a paste-in patch (same edits as this branch; backups `*.before_cp24`).
Failure: first submission (jobs 7203081–86) omitted the GPU flags, because `run_e6.sbatch` has no
`#SBATCH --gres` line and the flags go on the command line; the jobs landed on CPU partitions
and were cancelled (7203081/82 had started; their result folders hold only a failed vLLM start).
Resubmitted with `--account=coc --qos=coc-ice --partition=ice-gpu --gres=gpu:a100:1`, COPIES=24, seed 0:
random 7203097 / 98 / 99 and batch 7203100 / 01 / 02 for gaps 60 / 15 / 3.
A100 jobs waited 1 h 45 min on Priority with no start estimate, so the same six runs were also
submitted on L40S (`--gres=gpu:l40s:1`), A100 jobs kept: random 7205116 / 17 / 18 and batch
7205119 / 20 / 21 for gaps 60 / 15 / 3. The two GPU sets double as a hardware check; vLLM's pool
size differs between them, so the simulator check must read each job's own pool from its log.

---

## 2026-11-21 — malhar (ICE) + Claude session — E6 LabGen — 24-copy traces

**Runs.** 12 jobs, all complete (120 sessions, real model, COPIES=24, seed 0): A100 random 7203097–99,
A100 batch 7203100–02, L40S random 7205116–18, L40S batch 7205119–21, gaps 60 / 15 / 3 min.
Random runs 3,497 calls, batch runs 3,473. Trace data in `~/experiments/E6-gpu-comparison-20261120-010146/a100/results`
on ICE (not in git). vLLM pool: A100 ~1.06 M tokens (56.5 GiB; an 80 GB card, unlike the
388,672-token A100 of 7187173–75), L40S 472,192 tokens (25.2 GiB).

**Instruments no longer the bottleneck.** Queueing 0 / 0 / 3 % of step time; median experiment
5.6–6.3 h. Live KV avg / peak 4.1 / 9.1, 11.3 / 20.7, 21.2 / 41.9 GiB (random) — as predicted
from the fake-model sweep. Batch arrivals raise peak live sessions at gap 15 (43 vs 36) and peak
KV at gap 3 (45 vs 42 GiB); averages barely move.

**Simulator vs vLLM.** Each job replayed at its own pool size (server_only, lru_drop): within
0.2–0.35 pt on all 12. Only L40S gap 3 evicted in vLLM: 85.37 vs 85.12 (random), 84.34 vs 84.15 (batch).

**A100 vs L40S traces.** Identical timing (virtual clock); only 7–8 % of prompts identical
(model replies differ by GPU). Sweep results agree within 0.2 pt, so they do not depend on the
exact replies.

**Pressure sweep** (edge_gpu, campus link, LRU → return-aware drop, A100-trace numbers):

| device | gap 60 random / batch | gap 15 random / batch | gap 3 random / batch |
|---|---|---|---|
| Jetson Orin 8G | 81.7→84.1 / 77.1→81.4 | 41.6→55.8 / 42.0→55.8 | 25.5→42.2 / 25.0→40.9 |
| RTX 3090 | 95.0→94.9 / 94.0→94.0 | 65.2→76.8 / 67.6→77.7 | 43.7→61.7 / 41.8→60.7 |
| Jetson AGX 64G | no pressure | no pressure | 93.8→94.1 / 92.6→93.7 |
| A100 80G | no pressure | no pressure | no pressure |

`blocked` = 0 in all 96 cells. The gap now sets pressure as intended. Hit rates under pressure
are far lower than in the 1-copy runs (Orin gap 3: 25 % vs 73 %): with single instruments most
live sessions sat in queues and only a few were making calls, so the working set was small; with
24 copies ~96 sessions step every few minutes. return-aware gains up to 17 pt here but still reads
TRUE step times (oracle). Burstiness changes hit rate by a few points either way; single seed.

---

## 2026-11-22 — malhar (ICE) + Claude session — E6 LabGen — seeds 1 and 2

**Runs.** L40S, COPIES=24, seeds 1 and 2, random and batch, gaps 60 / 15 / 3: jobs 7233043–54,
all complete (120 sessions; 3,824 / 3,748 calls for seed 1 random / batch, 3,892 / 3,628 for seed 2).
Queueing 0–4 %. Live KV avg / peak (random): 5.4 / 10.7, 14.1 / 27.9, 24.5 / 51.8 GiB (seed 1);
4.8 / 12.5, 12.7 / 29.6, 22.4 / 51.0 GiB (seed 2) — larger than seed 0.

**Simulator vs vLLM.** Within 0.05–0.34 pt on all 12; vLLM evicted in 6 of them (79.4–94.4 %).
Running total: 24 of 24 runs within 0.35 pt, 8 with real evictions.

**Pressure sweep, 3 seeds** (L40S traces 7205116–21 + 7233043–54; mean ± sd over seeds; LRU hit
rate and return-aware gain in points):

| device | arrivals | gap 60 | gap 15 | gap 3 |
|---|---|---|---|---|
| Jetson Orin 8G | random | 74.5±6.2, +4.9±2.1 | 37.1±3.9, +14.5±0.8 | 22.8±2.2, +16.4±0.5 |
| Jetson Orin 8G | batch  | 75.4±3.5, +5.0±0.8 | 41.4±4.8, +13.9±0.9 | 24.2±1.8, +16.3±0.6 |
| RTX 3090 | random | 93.1±2.0, +0.3±0.5 | 59.6±4.9, +13.1±1.5 | 39.1±3.9, +19.4±1.3 |
| RTX 3090 | batch  | 93.0±1.3, +0.4±0.4 | 66.6±6.8, +10.8±2.9 | 40.7±2.4, +19.2±0.5 |
| Jetson AGX 64G | random | no pressure | no pressure | 91.9±1.5, +1.4±0.9 |
| Jetson AGX 64G | batch  | no pressure | no pressure | 93.2±1.3, +0.8±0.6 |
| A100 80G | both | no pressure | no pressure | no pressure |

`blocked` = 0 in all 192 cells (seeds 0–2). The return-aware gain is stable across seeds (sd ≤ 3
pt); absolute LRU hit rates move 2–7 pt between seeds. Random vs batch differences are inside the
seed spread at n = 3 — no burstiness effect can be claimed yet. return-aware still reads TRUE step
times (oracle); its gain is an upper bound until it uses `declared_duration_s`.

---

## 2026-11-22 — Claude session — integrate-masih policies on the LabGen traces (CPU, simulator only)

**What.** Dax's `integrate-masih` (9fc4ae7, copied to the fork) run in a separate checkout on the six
L40S random-arrival 24-copy traces (seeds 0–2, gaps 15 and 3), Orin 8G and RTX 3090, campus link.
Not merged into this branch. Runner: `experiments/E6-larger-context/run_integrate_masih_on_labgen.py`.

**Reproduction check.** Its `lru_drop` / `return_aware_drop` on the seed-0 gap-3 trace give
25.36 / 42.10 (Orin) and 43.58 / 61.52 (3090) — identical to this branch.

**Failure caught: the declared-time error was silently off.** integrate-masih's `--trace` path
retimes unless regime is `coding`, and in `coding` `one_cell` sets `pol.noise = None`
(tier_sweep.py l.265), so `pred_declared_s*` = `pred_known` exactly (declared_n = 0). Its bridge
also squeezes arrivals into `--arrival-window`. The runner therefore replaces `rescale_arrivals`
and `retime_events` with identity and uses regime `lab_mid`; the error is then applied
(declared_n 3,704 per cell, mean e ≈ 0, 5.2–5.6 % outliers). Flag for Dax: a no-retime mode for
named-tool traces that keeps the error model.

**Results** (hit %, mean ± sd over 3 seeds):

| policy | Orin gap 15 | Orin gap 3 | 3090 gap 15 | 3090 gap 3 |
|---|---|---|---|---|
| LRU | 37.1 ± 3.9 | 22.8 ± 2.2 | 59.6 ± 4.9 | 39.1 ± 3.9 |
| return-aware (Masih, TRUE times) | 51.6 ± 3.5 | 39.2 ± 2.5 | 72.7 ± 3.4 | 58.5 ± 2.7 |
| pred_cond (history only, no declared time) | 37.5 ± 3.6 | 25.1 ± 2.1 | 58.3 ± 5.1 | 39.9 ± 2.9 |
| pred_known (Dax, exact declared time) | 57.3 ± 3.7 | 44.4 ± 3.3 | 77.8 ± 3.5 | 63.7 ± 3.1 |
| pred_declared s0/s1/s2 (±10 %, 5 % tail to 50 %) | 56.4–56.6 | 43.6–43.7 | 77.2–77.3 | 62.9–63.1 |

Dax's retention policy with realistic declaration error loses ≈ 0.7 pt against exact times and
stays ≈ 5 pt above Masih's return-aware even though that one reads true times; history alone
(pred_cond) is no better than LRU. On LabGen the gain comes from the declared return time.
Single error model (Dax's), random arrivals only. The vLLM plugin itself (E6-edgekv-vllm) was
not run; it needs a GPU.

**Naming clash.** integrate-masih has `experiments/E6-edgekv-vllm`; this branch has
`experiments/E6-larger-context`. One should be renumbered before any merge.

---

## 2026-11-22 — rename: E6-larger-context → E7-larger-context

Agreed with Dax: `integrate-masih` already has `experiments/E6-edgekv-vllm`, so this branch's LabGen
experiment becomes E7. Moved `experiments/E6-larger-context` → `experiments/E7-larger-context`,
`results/e6` → `results/e7`, `run_e6.sbatch` → `run_e7.sbatch`, `analyze_e6.py` → `analyze_e7.py`;
manifest names `labgen-e6-*` → `labgen-e7-*` (files and sha256 unchanged). Earlier entries in this
log keep the name E6 as written. ICE job folders and the `results/job_*` names produced before today
keep "e6" in their paths.

Also checked Dax's point 1 on this branch: the `native` regime keeps the declared-time error
(`pred_declared_s0` on the seed-0 gap-3 L40S trace: declared_n 3,377, hit 47.24 % vs 48.12 % exact),
because `one_cell` only drops the error in `coding`. integrate-masih has no `native` regime.

---

## 2026-11-22 — Claude session — E7: how much planned-time error the declared-return policy tolerates

**What.** Dax's declared-return retention policy (`PredictedReuseDrop("declared")`, already on this
branch) with error levels beyond his ±10 % model, added by
`experiments/E7-larger-context/declared_error_sweep.py` (extra registry entries only; nothing in
`src/` changed): e ~ U(−X, +X) on every step, no tail, X = 10/20/30/50/100 %, 3 error seeds each; and a
fixed bias, every step declared 30 % early (e = −0.30) or 30 % late (+0.30). Native regime (error
confirmed applied: declared_n 3,772 per cell, mean e ≈ 0 for the uniform arms). The six L40S
random-arrival 24-copy traces (seeds 0–2, gaps 15 / 3), Orin 8G and RTX 3090, campus link: 216 cells.

**Results** — hit %, mean over workload seeds (× error seeds); "kept" = (arm − LRU) / (exact − LRU):

| arm | Orin g15 | Orin g3 | 3090 g15 | 3090 g3 | kept |
|---|---|---|---|---|---|
| LRU | 37.1 | 22.8 | 59.6 | 39.1 | — |
| return-aware (Masih, TRUE times) | 51.6 | 39.2 | 72.7 | 58.5 | 72–79 % |
| exact declared time | 57.3 | 44.4 | 77.8 | 63.7 | 100 % |
| ±10 % | 56.8 | 44.0 | 77.4 | 63.2 | 97–98 % |
| ±20 % | 56.2 | 43.4 | 77.0 | 62.6 | 94–96 % |
| ±30 % | 55.6 | 42.9 | 76.7 | 62.1 | 91–94 % |
| ±50 % | 54.4 | 41.5 | 75.8 | 61.0 | 85–89 % |
| ±100 % | 50.7 | 36.8 | 73.4 | 57.0 | 65–76 % |
| all 30 % early | 52.3 | 39.8 | 73.6 | 58.5 | 75–79 % |
| all 30 % late | 57.2 | 44.2 | 77.8 | 63.6 | 99–100 % |

Random error costs little: ±50 % still keeps ~85–89 % of the gain, and only ±100 % falls to the
level of Masih's policy with true times. A systematic UNDER-estimate (steps run longer than
declared) costs 21–25 % of the gain; an over-estimate costs nothing. Likely mechanism, not yet
checked with an eviction log: once a step overruns its declaration the session looks overdue and
the policy no longer ranks it by return time (`declared_noise_diag.py` on integrate-masih reads
victims' fates and could confirm). Spread across error seeds is small (sd across 9 runs ≈ the
workload-seed sd). Uniform error shape and the bias levels are assumptions; random arrivals only.

---

## 2026-11-23 — Claude session — merged Masih's planned-time change (mahmed/t4-throughput 2fa5647)

**What Masih added.** `planned_duration_s` on ToolCall / ToolCallContext; the old LabGen demo
(`src/edgekv/labgen/agent_runner.py`, not E7) writes it as actual × lognormal(σ = 0.2, mean-unbiased);
the engine now passes the planned time as `expected_duration` to every NON-oracle policy, and the true
gap only when `oracle_stalls`; `tier_sweep --duration-source auto|planned|oracle` (auto = as before).

**Merge.** Three conflicts, all "both sides added the same idea": ToolCallContext keeps both
`declared_duration_s` (E7) and `planned_duration_s` (Masih); the bridge fills `planned_duration_s`
from either trace field, so E7 traces feed Masih's engine path; tier_sweep keeps both
`--duration-source` and the `--arrival-window none` default. Tests: 167 passed, failures only the
known environmental ones (AgentX data, Uni-Lab-OS submodule, httpx).

**Check on the seed-0 gap-3 L40S trace (Orin 8G).** Under `auto` every policy matches the pre-merge
numbers (LRU 25.36, return-aware 42.10, pred_known 48.12). Under `planned`, policies that ignore the
hint are unchanged (pred_cond 27.48, residual-life 21.71, trace-profile-by-tool 43.37, survival 27.19);
the two that use it drop: return-aware 42.10 → 34.50, pred_known 48.12 → 43.94.
In E7 traces made with DECLARED_SIGMA=0 the planned time is the step's NOMINAL time (base_s), so the
error is LabGen's own step-time variation: actual / planned median 1.00, 10th–90th pct 0.67–1.48,
19 % of steps run > 30 % over plan. Share of the exact-time gain over LRU kept: return-aware ≈ 54 %,
declared-return ≈ 82 %. Note the two error models differ: Masih's centres the plan on the ACTUAL
duration; E7's planned time is the nominal duration the protocol states. One trace, one seed.

---

## 2026-11-24 — malhar (ICE) + Claude session — Dax's EdgeKV vLLM plugin on a LabGen trace (first real-hardware run)

**Setup.** Branch `mj/simdrive-labgen` (1645608 + f027fbd): `simdrive --workload labgen` on the E7 seed-0 gap-3
L40S trace (job 7205118), first 16 sessions in arrival order, last 10 requests each (160 requests), all
sessions launched together (`--schedule sim`), K = 2, link lan_40g, edge KV 8 GiB (149,792 tokens), CPU
staging 8 GiB, max_num_seqs 8, max_tokens fixed:1, declared = true gap / K, vLLM 0.33.0 on ICE L40S,
calibration pace_gpu_vllm033 (no L40S file). Jobs 7287959 (lru) / 7287960 (tiering_lru) / 7287961
(edgekv_lazy), each 160/160 requests, 0 errors, ~2 h 22 min of driving. 16 sessions rather than Dax's 8:
8 LabGen sessions peak at ~97k live tokens and never fill the 8 GiB cache.

**Failures before this.** Jobs 7266800–02 died at engine start: flashinfer JIT-builds its sampling
kernel and could not find `ninja` (installed in the env, but the env's bin was not on PATH). Fixed in
`scripts/remote/ice/env.sh` (PATH + `VLLM_USE_FLASHINFER_SAMPLER=0`). Earlier H200 submissions waited 2 h
with no start and were cancelled.

**Results** (vLLM's own counters; "return" = every request after a session's first):

| arm | prompt tokens served from cache | return TTFT mean | return TTFT p95 | returns > 1 s |
|---|---|---|---|---|
| lru | 75.3 % | 0.42 s | 2.13 s | 18 / 144 |
| tiering_lru | 89.0 % | 0.31 s | 0.85 s | 7 / 144 |
| edgekv_lazy | 89.0 % | 0.45 s | 2.36 s | 13 / 144 |

Ceiling (every earlier block of the session kept forever, 64-token blocks): 88.1 %; both offloading
arms reach it (vLLM counts 16-token blocks, hence slightly above). LRU loses 13.7 pt.

**Simulator check.** The LRU run's 160 requests, at their real submit times, replayed through
`tier_sweep` (server_only, one tier of 149,792 tokens, lru_drop): **74.82 % vs vLLM 75.29 %**;
lru_infinite 89.21 % vs the offloading arms' 89.0 %. Standalone `replay_check.py` (64-token LRU, 2,340
blocks): 72.9 %. Mistake caught on the way: the first replay used `--sessions 120`, which tiled the 16
sessions to 120 at identical times and gave 11.07 % — the same tiling artifact as the 18 Nov
`blocked` counts. Rule 3 again: the row's own `n_requests` (1,200) gave it away.

**Reading.** On real vLLM, offloading recovers everything LRU loses, as the simulator says. EdgeKV
matches tiering on reuse but not on latency: on some returns with the same cached-token count it waits
seconds longer (e.g. 8.7 s vs 4.3 s, 3.1 s vs 0.09 s), consistent with blocks it dropped or wrote back
being fetched at return time (decisions: 252 drop, 120 jit_skipped, 24 jit_fired, 2 fetch_on_return).
On a 40 Gb/s link, fetching is nearly free, so write-through tiering is the better strategy; EdgeKV's
case is a slow link, where keeping everything everywhere is not possible. Not yet run: campus_wan_ice.
One run per arm (TTFT includes contention from 16 sessions launched at once), one trace, one GPU type.

---

## 2026-11-25 — malhar (ICE) + Claude session — EdgeKV plugin on LabGen, slow link (campus_wan_ice)

**Setup.** As the 24 Nov runs, but `LINK=campus_wan_ice` (measured 74.7 Mb/s down / 121 up, 14 ms; ×2 at K = 2),
`--time=04:00:00`. Jobs 7299779 (lru) / 7299780 (tiering_lru) / 7299781 (edgekv_lazy), each 160/160 requests, 0 errors.

| link | arm | prompt tokens from cache | return TTFT mean | p95 | returns > 1 s |
|---|---|---|---|---|---|
| lan_40g | lru | 75.3 % | 0.42 s | 2.13 s | 18 / 144 |
| lan_40g | tiering_lru | 89.0 % | 0.31 s | 0.85 s | 7 / 144 |
| lan_40g | edgekv_lazy | 89.0 % | 0.45 s | 2.36 s | 13 / 144 |
| campus_wan_ice | lru | 75.3 % | 0.48 s | 2.02 s | 21 / 144 |
| campus_wan_ice | tiering_lru | 89.0 % | 6.43 s | 41.6 s | 30 / 144 |
| campus_wan_ice | edgekv_lazy | 79.9 % | 0.34 s | 1.85 s | 13 / 144 |

**Reading.** On the slow link write-through tiering still reuses everything, but the link saturates: 15.4 GB
uploaded, 10,328 s of upload queueing in total, worst backlog 236 s, so returns wait for their blocks
(p95 41.6 s). EdgeKV moved nothing over the link (0 jobs either way; decisions: 199 drop, 128 retain) and
kept memory on the GPU by declared return time: +4.6 pt reuse over LRU with the lowest TTFT of the three.
On the fast link the order is reversed (tiering best on latency). EdgeKV's advantage is adapting to the
link, not beating tiering on a fast one. One run per arm; same trace and caveats as 24 Nov.

**Queued 2026-11-25 (ICE L40S).** Plugin repeat on a second trace (seed 1, gap 3, LabGen job 7233047), both
links: lan_40g 7325870 / 71 / 72, campus_wan_ice 7325873 / 74 / 75 (lru / tiering_lru / edgekv_lazy). LabGen
FANOUT=4, COPIES=24, seed 0, gaps 15 / 3: jobs 7325876 / 77. Fanout path checked first with the fake model
(gap 15): 4,645 calls vs 3,497, 287 instants with 2–4 simultaneous calls from one session, busiest minute
16 vs 7 calls; the bridge loads all 4,645, `blocked` 0 for every policy. Hit rates rise with fanout
(LRU 52.7 → 65.0 % on Orin) because the parallel calls share their parent's prefix, so fanout and
non-fanout hit rates are not directly comparable — compare policies within a trace.
