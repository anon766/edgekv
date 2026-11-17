"""Bits shared by kv_bench and prefill_bench: engine construction and provenance.

Imports vLLM lazily so `--help` and `--dry-run` work on a login node without CUDA.
"""
from __future__ import annotations

import math
import os
import platform
import random


def env_provenance() -> dict:
    import torch
    import vllm

    return {
        "vllm": vllm.__version__,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "node": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
    }


def rope_overrides(model_max_pos: int, want_len: int) -> dict:
    """hf_overrides that let the engine accept prompts longer than the model's
    native window, using YaRN. Qwen2.5 documents exactly this recipe. Output
    quality past the native window is NOT what we measure -- prefill FLOPs are the
    same under any rope scaling -- so timing stays valid; say so in the YAML."""
    if want_len <= model_max_pos:
        return {}
    factor = math.ceil(want_len / model_max_pos * 100) / 100
    # vLLM >= 0.33 (`_get_and_verify_max_len`) no longer multiplies the derived window by the
    # YaRN factor: like Transformers it expects `max_position_embeddings` to be the ALREADY
    # scaled value, so we override it too (flat keys are applied with `config.update`).
    # The rotary layer still reads `original_max_position_embeddings` from rope_scaling.
    return {"rope_scaling": {"rope_type": "yarn", "factor": factor,
                             "original_max_position_embeddings": model_max_pos},
            "max_position_embeddings": math.ceil(model_max_pos * factor)}


def native_max_pos(model: str) -> int:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model)
    return int(getattr(cfg, "max_position_embeddings", 0) or 0)


def random_token_ids(n: int, vocab: int, seed: int) -> list[int]:
    """Uniform random ids from the middle of the vocab -- no special tokens, no
    accidental shared prefixes between prompts (prefix caching is off anyway)."""
    rng = random.Random(seed)
    lo, hi = 1000, max(1001, vocab - 1000)
    return [rng.randrange(lo, hi) for _ in range(n)]


def build_llm(model: str, *, max_model_len: int, enable_prefix_caching: bool,
              gpu_memory_utilization: float, max_num_batched_tokens: int | None = None,
              extra_hf_overrides: dict | None = None, seed: int = 0):
    """Construct an in-process vLLM engine so the engine core's internals are
    reachable (VLLM_ENABLE_V1_MULTIPROCESSING=0 must be set BEFORE import)."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM

    kw = {"model": model, "max_model_len": max_model_len, "seed": seed,
          "enable_prefix_caching": enable_prefix_caching,
          "gpu_memory_utilization": gpu_memory_utilization,
          "tensor_parallel_size": 1, "dtype": "auto", "trust_remote_code": False}
    if max_num_batched_tokens:
        kw["max_num_batched_tokens"] = max_num_batched_tokens
    if extra_hf_overrides:
        kw["hf_overrides"] = extra_hf_overrides
    return LLM(**kw)


def engine_core(llm):
    """The in-process EngineCore (needs multiprocessing off)."""
    ec = llm.llm_engine.engine_core
    return getattr(ec, "engine_core", ec)
