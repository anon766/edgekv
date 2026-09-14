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
