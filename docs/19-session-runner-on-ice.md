# Building and running TraceLab's `session_runner` on PACE ICE

Written 2026-10-14 for Malhar's question ("can I run your session_runner on ICE? the log
says the binary isn't built on ICE"). Short answer: there is no binary to copy. It is an
~11-minute Rust build from the `third_party/TraceLab` submodule that is already in the
edgekv checkout, and this page is the recipe, verified on a PACE RHEL 9 login node.

## What `session_runner` is

The closed-loop replay client from `third_party/TraceLab/replay` (Rust, Apache-2.0,
submodule pinned at `11b8b14`). It replays trace-shaped sessions (`prefix_len`,
`input_len`, `output_len`, `tool_wait_after_ms`) against any OpenAI-compatible
`/v1/completions` endpoint, builds prompts from a text pool (enwik9) so no private prompts
are replayed, and logs one JSONL row per request including the server's `cached_tokens`.
E1's APC gate (`scripts/remote/pace/apc_gate.sbatch`, `experiments/E1-calibration/result.md`
§5.4) is built on it. `docs/03-workloads.md` has the data flow; the runner's own
`README.md` in that directory documents every flag.

## Why there is nothing to copy from Phoenix

| problem | detail |
|---|---|
| location | the only built copy lives on **Phoenix scratch** (`/storage/scratch1/7/avandevoorde3/cargo_target/tracelab/release/session_runner`, see `scripts/remote/pace.md`). ICE mounts neither Phoenix scratch nor the `r-ag117-0` project share. |
| linkage | it was built on 2026-09-16 with PACE's default `gcc/12.3.0` Spack module loaded, so `ldd` resolves `libstdc++.so.6`, `libgcc_s.so.1` and `libz.so.1` to `/usr/local/pace-apps/spack/packages/linux-rhel9-x86_64_v3/gcc-11.3.1/gcc-12.3.0-…/lib64/` on Phoenix. Those paths are not guaranteed on another cluster. (A Rust binary needs libstdc++ here because the `tokenizers` crate compiles a C++ suffix-array helper.) |
| toolchain | PACE's system `cargo` is 1.84, too old for TraceLab's lockfile (`edition2024` dependencies). You need a rustup toolchain of your own. |

So: build it yourself. The steps below are what produced a working binary on Phoenix when
repeated in a clean environment on 2026-10-14 (`module purge`, system gcc 11.5, rustc 1.98.1).

## Build (11 minutes on a Phoenix login node on 2026-10-14; no GPU, no sbatch)

```bash
# 0. the source: edgekv's submodule, pinned at 11b8b14
cd <your edgekv checkout>
git submodule update --init third_party/TraceLab
git -C third_party/TraceLab rev-parse --short HEAD     # 11b8b14

# 1. a Rust toolchain in scratch. Home is 20 GB on PACE; rustup (580 MB) + cargo cache (210 MB) + the release build (490 MB) is ~1.3 GB.
#    --no-modify-path leaves your shell rc files alone; put these three exports in your own
#    env file instead and source it per shell.
export RUSTUP_HOME=$HOME/scratch/rustup CARGO_HOME=$HOME/scratch/cargo_home
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
export PATH=$CARGO_HOME/bin:$PATH
rustc --version                                        # 1.9x stable; anything ≥ 1.85 works

# 2. build against SYSTEM libraries so the binary runs on every RHEL 9 node of the cluster
module purge                      # do NOT build with gcc/12.3.0 loaded (see "linkage" above)
unset LD_PRELOAD                  # drop PACE's xalt preload from the build environment
which gcc                         # must print /usr/bin/gcc
export CARGO_TARGET_DIR=$HOME/scratch/cargo_target/tracelab      # keep build artefacts out of home
cargo build --release --manifest-path third_party/TraceLab/replay/Cargo.toml --bin session_runner

# 3. check the result
ldd $CARGO_TARGET_DIR/release/session_runner           # every line should resolve under /lib64
$CARGO_TARGET_DIR/release/session_runner --help
```

Build-time requirements, all present as system packages on PACE login nodes: `gcc`/`cc`
11.x, `pkg-config`, `openssl-devel` (`/usr/include/openssl/ssl.h`, needed by `reqwest`'s
native-tls). If `openssl-sys` cannot find headers on a compute node, build on the login node
(cargo builds are tolerated there) or set `OPENSSL_DIR` to an OpenSSL module's prefix. If
`cargo` says the lockfile needs a newer Rust, `rustup update stable`.

Expected `ldd` after a clean build:

```
libssl.so.3 libcrypto.so.3 libstdc++.so.6 libgcc_s.so.1 libm.so.6 libz.so.1 libc.so.6   (all /lib64)
```

## Data it needs

| input | what E1 used | how to get it on ICE |
|---|---|---|
| `--text-file` | enwik9 (1 GB, the first 10⁹ bytes of English Wikipedia) | `curl -O http://mattmahoney.net/dc/enwik9.zip && unzip enwik9.zip` into scratch. Wikipedia licence; we do not redistribute it. Any ≥ 500 MB UTF-8 text works. |
| `--tokenizer` | `tokenizer.json` of `Qwen/Qwen2.5-7B-Instruct` | comes with the model: `$HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/tokenizer.json`, or pass the repo id `Qwen/Qwen2.5-7B-Instruct` and the runner fetches just that file (needs network, so login node) |
| `--trace` | `third_party/TraceLab/replay/examples/multi_session_large.csv` (48 sessions / 303 rounds) and `experiments/E1-calibration/apc_slice.csv` (16 sessions / 373 rounds) | both in the checkout |
| full coding trace | `tracelab_coding_trace_full.csv` (33 MB) exported from the v0.0.2 release DuckDB with TraceLab's `artifacts/trace_facts/csv_export` | release assets: URLs and sha256 in `data/manifest.yaml` (CC-BY-4.0); `scripts/bootstrap.sh` fetches them |

## Smoke test without a GPU

```bash
$CARGO_TARGET_DIR/release/session_runner --dry-run --max-model-len 131072 \
    --trace experiments/E1-calibration/apc_slice.csv \
    --text-file /dev/null --tokenizer /dev/null --model qwen
```

Dry-run parses the CSV, prints the workload summary and exits before touching the corpus,
tokenizer or any server. Expected output for the slice:

```
workload summary | sessions=16 steps=373 max_prompt_len=100492 max_prefix_len=95655 max_input_len=85132 max_output_len=10729 total_output_len=175027 ...
```

## Running it exactly as E1 did

Server (vLLM 0.29 in your own env, one GPU; ICE's V100s cannot run vLLM 0.29's kernels,
use A100/H100/L40S). The two `--enable-*` flags are mandatory for the measurement:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port $PORT --served-model-name qwen \
    --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
    --max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
    --kv-cache-memory-bytes $((8<<30))
```

Client, in the same job once `curl http://127.0.0.1:$PORT/health` answers:

```bash
$CARGO_TARGET_DIR/release/session_runner \
    --trace experiments/E1-calibration/apc_slice.csv --text-file $SCR/enwik9 \
    --tokenizer $HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*/tokenizer.json \
    --model qwen --base-url http://127.0.0.1:$PORT/v1 --max-active-sessions 1 \
    --max-model-len 131072 --fail-on-context-overflow --stream-idle-timeout-secs 1800 \
    --summary-path summary.json --log-path rounds.jsonl
```

`rounds.jsonl` is what `python -m edgekv.calib.apc_sim --log rounds.jsonl --num-blocks
<kv_cache_size_tokens/16>` consumes (`kv_cache_size_tokens` is in vLLM's log line
"GPU KV cache size: N tokens"). `scripts/remote/pace/apc_gate.sbatch` is the complete,
working Slurm version of this for Phoenix; port the `#SBATCH` header to ICE's account /
partition names and it should run unchanged.

## Things to know before trusting a run

- `--enable-prompt-tokens-details` is what makes `server_cached_prompt_tokens` non-null.
  The runner's start-up probe aborts if the server reports no cached tokens, so a server
  started without it fails fast instead of logging 0 % silently.
- The first real run tokenises ~100 M tokens of enwik9 into the pool (a minute or two of
  CPU); `--token-pool-limit` shrinks that for a quick check, at the cost of the
  no-repeat guarantee for long prompts.
- `--max-active-sessions 1` replays sessions one at a time (E1's uncontended gate);
  E1 also ran 4. Without the flag every session starts at its recorded `arrival_time`.
- Everything is wall-clock: `tool_wait_after_ms` sleeps are real, so the 373-round slice
  takes roughly its recorded duration.
