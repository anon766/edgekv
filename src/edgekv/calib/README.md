# Calibration benchmarks

Each module measures one thing and emits YAML into `calibration/`. Never hand-edit a
measured file — re-run the benchmark, so the number always has a reproducible origin.

| Module | Measures | Needs |
|---|---|---|
| `mem_bench.py` | DRAM sequential read/write bandwidth | nothing — **runs on this laptop today** |
| `nvme_bench.py` | NVMe sequential + 4K-random bandwidth, O_DIRECT | local NVMe — **runs on this laptop today** |
| `prefill_bench.py` | Prefill time vs. context length → fitted `t = a·n^b` | GPU + vLLM (P2, W2) |
| `kv_bench.py` | KV bytes/token from a live engine | GPU + vLLM (P2, W2) |
| `hbm_bench.py` | HBM↔DRAM copy bandwidth, pinned and pageable | CUDA (P2, W2) |
| `link_bench.py` | `iperf3` between two endpoints | Jetson + Azure/PACE (P2, W2) |

Log every run in `docs/04-experiment-log.md` with the machine and the resulting SHA.
