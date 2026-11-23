# EdgeKV vLLM Runbook: Milestones 1–4

This guide covers the request-argument, scheduler, and simulated connector
checks. Milestones 3–4 move **synthetic bytes** through the simulated link and
exercise transfer timing and block protection. They do not save or restore
actual vLLM KV tensors.

## Before you start

You need a working vLLM Python environment, a local model directory containing
`config.json` (and model weights for the live server), and the EdgeKV checkout.
The pinned source revision is in [`vllm/docs/PINNED_REVISION.md`](../vllm/docs/PINNED_REVISION.md).
Run server commands on a machine where this vLLM build can run the model. A
GPU is not required for the scheduler-only checks in Milestone 2.

The examples below assume the vLLM environment is `vllm/.venv`. If your
environment has a different path, replace it in the commands. If you created
the environment with `venv` and it has no pip, run
`vllm/.venv/bin/python -m ensurepip --upgrade` first.

Install the local EdgeKV package into that environment once:

```bash
cd vllm
./.venv/bin/python -m pip install --no-deps -e ..
cd ..
```

Set `MODEL` to your local model directory. Use the full snapshot directory,
the one that contains `config.json`, rather than the parent `snapshots/`
directory.

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<snapshot-hash>"
```

## Start the EdgeKV-enabled vLLM server

Run this from the repository root in a terminal and leave it running:

```bash
./vllm/.venv/bin/python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name edgekv-smoke \
  --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 512 --max-num-seqs 2 \
  --kv-cache-memory-bytes 1073741824 \
  --scheduling-policy edgekv \
  --kv-transfer-config '{"kv_connector":"EdgeKVConnector","kv_connector_module_path":"vllm.edgekv.connector","kv_role":"kv_both"}'
```

If your local checkout uses a different `serve` entry point, use its vLLM
serve command with the same options. Wait for “Application startup complete”
before running a smoke script.

## Milestone 1: request arguments reach vLLM

From a second terminal at the repository root, run the focused request test:

```bash
cd vllm
./.venv/bin/python -m pytest --noconftest tests/v1/test_request.py \
  -k 'request_preserves_edgekv_extra_args or scheduler_logs_only_flat_edgekv_request_args' -q
cd ..
```

Then check the live API path:

```bash
./vllm/.venv/bin/python scripts/edgekv_vllm_smoke.py \
  --base-url http://127.0.0.1:8000 --model edgekv-smoke
```

In the server terminal, look for `tool_start` and `request_args`. The latter
should contain flat `edgekv_*` values. In this smoke script, the tool finishes
before its timing arguments are sent with the subsequent model request.

## Milestone 2: scheduler policy and preemption

This validation constructs vLLM's scheduler and exercises queue ordering,
score updates, preemption, and default FCFS behavior. It does not start an API
server or load model weights. It needs a local model config; the script finds
the cached Qwen3-0.6B snapshot by default, or you can pass `--model`.

```bash
./vllm/.venv/bin/python scripts/milestone2_validation.py
```

With a different model path:

```bash
./vllm/.venv/bin/python scripts/milestone2_validation.py --model "$MODEL"
```

Expect individual `[PASS]` lines and `Milestone 2 scheduler validation passed.`
This checks the default FCFS scheduler path, but it is not a byte-for-byte
comparison against a saved pre-EdgeKV baseline run.

## Milestone 3: registry and simulated connector

First, run the scheduler/registry simulator check. It uses synthetic cache
metadata and a local simulated link; it does not start a server:

```bash
./vllm/.venv/bin/python scripts/milestone3_validation.py
```

Then, with the server still running, test the live connector and HTTP tool
events:

```bash
./vllm/.venv/bin/python scripts/milestone3_live_connector_smoke.py \
  --base-url http://127.0.0.1:8000 --model edgekv-smoke
```

The live script creates a session prefix, exercises an early tool return and
a later return, sends a resumed request, and checks duplicate and overlapping
tool events. It also seeds two distinct sessions with cached blocks, starts the
later-deadline session first, and then starts an earlier-deadline session.
Check that both sessions have captured keys and that the earlier session's
fetches are scheduled before the later session's pending fetches. In the
server log, look for captured session block keys, `EdgeKV EDF scheduled fetch`,
`simulated_transfer_cancelled`, and `simulated_transfer_complete`. The `bytes`
field reflects the cache group's configured block size (for example, the
validated run reported 524288 bytes per block).

These are simulated transfers of synthetic bytes. They do not prove that vLLM
can copy KV tensors to a remote tier, restore them to newly allocated blocks,
or produce output equal to recomputation. Those checks require tensor staging
and a suitable GPU setup.

## Milestone 4: idle JIT timing and safe blocks under allocation pressure

Milestone 4 adds tensor-free control flow to the live connector path:

- At tool start, each block is queued with its session's expected return
  deadline. The worker's EDF planner orders ready fetches from all sessions
  sharing that worker's downlink, accounting for transfer service time and
  current queue backlog.
- Worker event-loop timers run independently of model steps, so the JIT fetch
  can start while EngineCore is idle. The EngineCore polls completions during
  idle waits while a source block is pinned.
- The scheduler temporarily pins cached session blocks while synthetic uploads
  are pending. This keeps vLLM's block pool from recycling those source pages
  during the upload. Completion or cancellation releases the pin; ordinary
  vLLM allocation and preemption policy then continues.
- Allocation-pressure logs report protected in-flight blocks and eligible
  leaves. The logs make the control decision inspectable; they do not replace
  vLLM's victim selection with EdgeKV cost-based eviction.

Run the live check with the server from above:

```bash
./vllm/.venv/bin/python scripts/milestone3_live_connector_smoke.py \
  --base-url http://127.0.0.1:8000 --model edgekv-smoke
```

Look for `EdgeKV queued synthetic JIT fetch for global EDF`,
`EdgeKV EDF scheduled fetch`, `EdgeKV synthetic JIT fetch fired`,
`edgekv_blocks_protected`,
`simulated_upload_complete`, and `simulated_transfer_cancelled` for the early
return case. The fetch log includes its scheduled start, actual start, and
lateness relative to the expected return. Allocation-pressure events are only
emitted when vLLM's normal allocation attempt fails; the smoke may not create
enough pressure to produce one. Unit coverage verifies that a pinned cached
block cannot be reused by the pool until its upload completes.

This milestone validates deadline calculation, idle timer execution, upload
completion/cancellation handling, and source-page lifetime control. It does
not validate tensor upload, remote restore into new KV pages, computation
resumption from restored KV, output equivalence, profile-based cost decisions,
or a real network/cache backend. Those remain later work.

## Tests

Run the focused EdgeKV unit suite from the vLLM checkout:

```bash
cd vllm
./.venv/bin/python -m pytest --noconftest tests/v1/test_edgekv.py -q
```

