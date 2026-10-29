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
