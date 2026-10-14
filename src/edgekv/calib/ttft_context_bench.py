"""TTFT vs CACHED context length (the term the cost model lacks; M1b 2026-10-14).

`recompute_time(n)` prices the prefill of the n uncached tokens. But the first decode step
attends over the whole context, cached or not, so TTFT grows with the cached prefix even when
the uncached suffix is constant: M1b measured 33 -> 85 ms for 5k -> 24k cached tokens at
~216 uncached tokens on an A100. This bench measures that slope on a GPU:

  for each context length L: build a random prompt of L tokens; run it once (populates the
  prefix cache); then time generate(max_tokens=1) for prompt = same L tokens + `--new` fresh
  tokens, `--reps` times (median). Prefix caching ON. Writes `ttft_context.<device>` into the
  calibration file: points, a linear fit  ttft_s = a + b * L  (b in s per cached token), and
  the uncached-token count used.

    $PY -m edgekv.calib.ttft_context_bench --model Qwen/Qwen2.5-7B-Instruct --out calibration/pace_gpu_a100.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from ._vllm_common import build_llm, native_max_pos, rope_overrides
from ._yaml_merge import merge_into_yaml, run_meta


def _gen(llm, ids, sp) -> float:
    from vllm import TokensPrompt
    t0 = time.perf_counter()
    out = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    assert len(out[0].outputs[0].token_ids) >= 1
    return dt


def run(a) -> dict:
    from vllm import SamplingParams
    sizes = [int(s) for s in a.sizes.split(",")]
    want = max(sizes) + a.new + 64
    overrides = rope_overrides(native_max_pos(a.model), want)
    llm = build_llm(a.model, max_model_len=want, enable_prefix_caching=True,
                    gpu_memory_utilization=a.gpu_memory_utilization, extra_hf_overrides=overrides)
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    rng = random.Random(a.seed)
    vocab = 150_000
    points = []
    for L in sizes:
        ctx = [rng.randrange(100, vocab) for _ in range(L)]
        _gen(llm, ctx, sp)                                  # populate the cache with the context
        reps = []
        for r in range(a.reps):
            new = [rng.randrange(100, vocab) for _ in range(a.new)]
            reps.append(_gen(llm, ctx + new, sp))           # L cached + `new` uncached
        reps.sort()
        base = []
        for r in range(a.reps):                             # the same `new` tokens with NO cached context
            new = [rng.randrange(100, vocab) for _ in range(a.new)]
            base.append(_gen(llm, new, sp))
        base.sort()
        p = {"context_tokens": L, "uncached_tokens": a.new, "median_s": reps[len(reps) // 2], "min_s": reps[0],
             "reps_s": reps, "no_context_median_s": base[len(base) // 2]}
        points.append(p)
        print(f"# L={L:6d}: ttft {p['median_s']*1e3:7.1f} ms (min {p['min_s']*1e3:.1f}); no-context {p['no_context_median_s']*1e3:.1f} ms", flush=True)
    xs = [p["context_tokens"] for p in points]
    ys = [p["median_s"] for p in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    a0 = my - b * mx
    resid = max(abs(a0 + b * x - y) / y for x, y in zip(xs, ys)) * 100
    return {"points": points, "fit_linear": {"a": a0, "b_per_token": b, "max_abs_resid_pct": resid},
            "ms_per_1k_context_tokens": b * 1e3 * 1e3, "uncached_tokens": a.new, "overrides": overrides}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="server_gpu")
    ap.add_argument("--sizes", default="1024,2048,4096,8192,16384,24576,32768")
    ap.add_argument("--new", type=int, default=224, help="uncached tokens appended (M1b median ~216)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--out", default="calibration/pace_gpu.yaml")
    a = ap.parse_args()
    r = run(a)
    import torch
    doc = {"meta": run_meta("ttft_context_bench", gpu=torch.cuda.get_device_name(0)),
           "ttft_context": {a.device: {
               "model": a.model, "gpu": torch.cuda.get_device_name(0), "measured_on": time.strftime("%Y-%m-%d"),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "uncached_tokens": a.new, "reps": a.reps,
               "fit_linear": {k: float(f"{v:.5g}") for k, v in r["fit_linear"].items()},
               "ms_per_1k_context_tokens": float(f"{r['ms_per_1k_context_tokens']:.4g}"),
               "method": ("LLM.generate(max_tokens=1) on L cached random tokens + `uncached_tokens` fresh ones, "
                          "prefix caching on, median of reps; the context is populated by one prior generate"),
               "raw_points": [{"context_tokens": p["context_tokens"], "median_s": float(f"{p['median_s']:.5g}"),
                               "min_s": float(f"{p['min_s']:.5g}"), "no_context_median_s": float(f"{p['no_context_median_s']:.5g}")}
                              for p in r["points"]],
               "hf_overrides": r["overrides"] or None}}}
    merge_into_yaml(a.out, doc, section_comment=f"# ttft_context.{a.device} MEASURED by edgekv.calib.ttft_context_bench -- do not hand-edit.")
    print(json.dumps({"ms_per_1k_context_tokens": r["ms_per_1k_context_tokens"], "fit": r["fit_linear"]}, indent=1))


if __name__ == "__main__":
    main()
