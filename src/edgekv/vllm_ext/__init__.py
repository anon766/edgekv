"""EdgeKV as an in-process vLLM plugin (no fork).

The simulator's declared-duration rules (sim/policies/timing.py, sim/policies/predicted_reuse.py)
re-expressed on vLLM 0.33's out-of-tree offloading hooks:

  spec.py       EdgeKVOffloadingSpec   loaded by `kv_connector_extra_config.spec_module_path`
  manager.py    EdgeKVOffloadingManager  GPU -> CPU staging -> server tier; gates, lazy write-back, JIT
  policy.py     DeclaredNeedCachePolicy  CPU-tier eviction by latest declared next need
  link_tier.py  LinkShapedFsTier         the "server" = fs tier whose transfers finish at link speed

The pure modules (costs, sessions, gates, linkshape, prompts, decisions) import no vLLM and are
tested in the repo .venv; the four above import vLLM and are exercised in the vllm env only.
Everything here runs inside the engine-core process, so it must stay light (yaml only).
"""
VLLM_MIN = "0.33"
