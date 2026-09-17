"""KV bytes/token read from a LIVE vLLM engine, not derived from config.

Why a live engine: `edgekv.sim.cost.kv_bytes()` scales every capacity result in
the project by this one number. Config arithmetic (2 * layers * kv_heads * head_dim
* dtype_bytes) is right for a plain fp16 GQA model and wrong by an integer factor
the moment the engine quantises the KV cache, pads pages, or the model uses MLA,
sliding windows or hybrid layers. Reading the engine's own KVCacheSpec per layer
gives the bytes the engine actually reserves per token, and the engine's reported
capacity gives an independent cross-check (bytes reserved / tokens of capacity).

    python -m edgekv.calib.kv_bench --model Qwen/Qwen2.5-7B-Instruct \
        --out calibration/pace_gpu.yaml      # merges the `models` section

Runs in ~1 min on any CUDA node. The model only needs to load, not generate.
"""
from __future__ import annotations

import argparse
import re

from ._vllm_common import build_llm, engine_core, env_provenance
from ._yaml_merge import merge_into_yaml, run_meta


def _config_derived(model_config) -> dict:
    """The textbook number, computed the way literature_defaults.yaml does, from
    the engine's view of the HF config -- so the comparison is like for like."""
    from vllm.config import ParallelConfig
    from vllm.utils.torch_utils import get_dtype_size  # type: ignore

    n_layers = model_config.get_num_layers(ParallelConfig())
    kv_heads = model_config.get_total_num_kv_heads()
    head_dim = model_config.get_head_size()
    dtype_bytes = get_dtype_size(model_config.dtype)
    return {
        "n_layers": int(n_layers), "n_kv_heads": int(kv_heads), "head_dim": int(head_dim),
        "kv_dtype_bytes": int(dtype_bytes),
        "kv_bytes_per_token": int(2 * n_layers * kv_heads * head_dim * dtype_bytes),
    }


def measure(model: str, gpu_memory_utilization: float, max_model_len: int) -> dict:
    llm = build_llm(model, max_model_len=max_model_len, enable_prefix_caching=True,
                    gpu_memory_utilization=gpu_memory_utilization)
    core = engine_core(llm)
    vcfg = core.vllm_config
    cache_cfg = vcfg.cache_config

    # 1. Per-layer spec: what the engine reserves for one block of one layer.
    specs = core.model_executor.get_kv_cache_specs()[0]  # worker 0
    layers = []
    for name, spec in specs.items():
        layers.append({
            "layer": name, "kind": type(spec).__name__, "block_size": int(spec.block_size),
            "num_kv_heads": int(getattr(spec, "num_kv_heads", 0)),
            "head_size": int(getattr(spec, "head_size", 0)),
            "dtype": str(getattr(spec, "dtype", "")),
            "page_size_bytes": int(spec.page_size_bytes),
            "unpadded_page_size_bytes": int(getattr(spec, "unpadded_page_size_bytes", spec.page_size_bytes)),
        })
    block_sizes = {l["block_size"] for l in layers}
    assert len(block_sizes) == 1, f"mixed block sizes {block_sizes}; bytes/token is per-group then"
    block_size = block_sizes.pop()
    engine_bpt = sum(l["page_size_bytes"] for l in layers) / block_size
    unpadded_bpt = sum(l["unpadded_page_size_bytes"] for l in layers) / block_size
    kinds = sorted({l["kind"] for l in layers})

    # 2. Capacity cross-check: bytes the engine set aside / tokens it says fit.
    avail = int(getattr(core, "available_gpu_memory_for_kv_cache", 0) or 0)
    tokens = int(getattr(cache_cfg, "kv_cache_size_tokens", 0) or 0)
    num_blocks = int(getattr(cache_cfg, "num_gpu_blocks", 0) or 0)
    capacity_bpt = (avail / tokens) if tokens else None

    derived = _config_derived(vcfg.model_config)
    ratio = engine_bpt / derived["kv_bytes_per_token"]
    return {
        "engine_bpt": engine_bpt, "unpadded_bpt": unpadded_bpt, "block_size": block_size,
        "n_attention_layers": len(layers), "layer_kinds": kinds,
        "cache_dtype": str(cache_cfg.cache_dtype),
        "num_gpu_blocks": num_blocks, "kv_cache_size_tokens": tokens,
        "available_kv_bytes": avail, "capacity_bpt": capacity_bpt,
        "config_derived": derived, "ratio_engine_over_config": ratio,
        "example_layer": layers[0], "env": env_provenance(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--name", default=None, help="key under models: (default: derived from --model)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--out", default="-", help="YAML path to MERGE into, or - for stdout")
    a = ap.parse_args()
    name = a.name or re.sub(r"[^a-z0-9.]+", "-", a.model.split("/")[-1].lower().replace("-instruct", ""))

    r = measure(a.model, a.gpu_memory_utilization, a.max_model_len)
    d = r["config_derived"]
    ex = r["example_layer"]
    note = (f"engine/config ratio = {r['ratio_engine_over_config']:.4f}. "
            + ("Engine agrees with the config-derived figure: no KV quantisation, no page "
               "padding, plain GQA." if abs(r["ratio_engine_over_config"] - 1) < 1e-6 else
               "ENGINE DIFFERS FROM CONFIG -- this factor propagates into F-2's byte table; "
               "see layer_kinds/cache_dtype for why."))
    doc = {
        "meta": run_meta("kv_bench", model=a.model, max_model_len=a.max_model_len, **r["env"]),
        "models": {
            name: {
                "hf_id": a.model,
                "kv_bytes_per_token": round(r["engine_bpt"]),
                "source": "vLLM KVCacheSpec.page_size_bytes summed over attention layers / block_size",
                "n_layers": d["n_layers"], "n_kv_heads": d["n_kv_heads"], "head_dim": d["head_dim"],
                "kv_dtype_bytes": d["kv_dtype_bytes"], "kv_cache_dtype": r["cache_dtype"],
                "config_derived_kv_bytes_per_token": d["kv_bytes_per_token"],
                "ratio_engine_over_config": float(f"{r['ratio_engine_over_config']:.6g}"),
                "engine": {
                    "block_size_tokens": r["block_size"],
                    "page_size_bytes_per_layer": ex["page_size_bytes"],
                    "unpadded_page_size_bytes_per_layer": ex["unpadded_page_size_bytes"],
                    "attention_layers": r["n_attention_layers"], "layer_kinds": r["layer_kinds"],
                    "num_gpu_blocks": r["num_gpu_blocks"],
                    "kv_cache_size_tokens": r["kv_cache_size_tokens"],
                    "available_kv_bytes": r["available_kv_bytes"],
                    "capacity_cross_check_bytes_per_token": (
                        float(f"{r['capacity_bpt']:.6g}") if r["capacity_bpt"] else None),
                },
                "note": note,
            }
        },
    }
    merge_into_yaml(a.out, doc, section_comment=(
        f"# models.{name} MEASURED by edgekv.calib.kv_bench from a live vLLM engine."))
    print(f"# {name}: engine {r['engine_bpt']:.0f} B/token  config {d['kv_bytes_per_token']} B/token"
          f"  ratio {r['ratio_engine_over_config']:.4f}  capacity-check "
          f"{(r['capacity_bpt'] or 0):.0f} B/token  block={r['block_size']} tok")


if __name__ == "__main__":
    main()
