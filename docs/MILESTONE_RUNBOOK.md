# EdgeKV vLLM Runbook: Milestones 1–3

This guide covers the current request-argument, scheduler, and simulated
connector checks. Milestone 3 moves **synthetic bytes** through the simulated
link. It does not save or restore actual vLLM KV tensors.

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
tool events. In the server log, look for captured session block keys,
`simulated_transfer_cancelled`, and `simulated_transfer_complete`. The
`bytes` field reflects the cache group's configured block size (for example,
the validated run reported 524288 bytes per block).

These are simulated transfers of synthetic bytes. They do not prove that vLLM
can copy KV tensors to a remote tier, restore them to newly allocated blocks,
or produce output equal to recomputation. Those checks require tensor staging
and a suitable GPU setup.

## Tests

Run the focused EdgeKV unit suite from the vLLM checkout:

```bash
cd vllm
./.venv/bin/python -m pytest --noconftest tests/v1/test_edgekv.py -q
```

