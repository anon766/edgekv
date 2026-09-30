# E1 APC gate — per-round server logs (copied from PACE `results/raw/pace/apc/`)

Six `session_runner` replays of TraceLab traffic against real vLLM 0.29 with prefix
caching on (`experiments/E1-calibration/result.md` §5.4). Per run:

| file | what |
|---|---|
| `rounds.jsonl` | one record per request, as logged by `session_runner`: `prefix_len`, `input_len`, `prompt_len`, `output_len_actual`, `server_cached_prompt_tokens`, timestamps (`post_timestamp`, `first_token_ms`, `complete_timestamp`) |
| `run.json` | provenance: KV capacity in tokens, window, sessions in flight, GPU, vLLM version, Slurm job |
| `sim.json` | `edgekv.calib.apc_sim`'s per-round replay of the same log (the E1 comparison) |
| `summary.json` | `session_runner`'s own run summary (planned vs server hit rate, TTFT percentiles) |
| `metrics_*.txt` | vLLM Prometheus counters before and after the run |

| run | in flight | KV tokens | server hit rate |
|---|---|---|---|
| `fixture_kv22g` | 1 | 421,088 | 81.47% |
| `slice_kv22g`, `slice_kv8g`, `slice_kv6.5g` | 1 | 421,088 / 149,792 / 121,696 | 92.35% (identical) |
| `slice_kv8g_c4` | 4 | 149,792 | 16.82% |
| `slice_kv6.5g_c4` | 4 | 121,696 | 16.31% |

Reproduce the comparison: `python -m edgekv.calib.apc_sim --log <run>/rounds.jsonl
--num-blocks <kv_cache_size_tokens/16> [--concurrent]`. The tiered engine inherits the
gate by matching `sim.json`'s per-round `sim_cached` in `server_only`.
