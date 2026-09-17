"""Prefill time vs. context length on a live vLLM engine, fitted as t = a * n^b.

`edgekv.sim.cost.recompute_time()` consumes exactly `prefill.<device>.{a, b}`.
Prefill is superlinear in context length (attention is quadratic; the MLP is
linear), so a single tokens/s number would flatter every cache policy equally and
hide the effect E2 looks for. The raw points are written next to the fit so a
reader can check the power law actually holds over 1k..200k instead of trusting
two coefficients.

What is measured: wall-clock of `LLM.generate()` for ONE request of n random
tokens with `max_tokens=1`, prefix caching OFF (we want pure recompute cost),
median of several repetitions. That includes one decode step and the engine's
scheduling overhead, both of which a real recompute also pays. The constant part is
estimated from a tiny prompt and reported as `overhead_s`; two fits are given, on
raw t and on t - overhead, so the modelling choice is visible.

Restartable: `--progress <json>` records each completed n; a preempted job picks
up where it stopped (this runs on the preemptible `embers` QOS on PACE).

    python -m edgekv.calib.prefill_bench --model Qwen/Qwen2.5-7B-Instruct \
        --sizes 1024,2048,4096,8192,16384,32768,65536,131072,204800 \
        --reps 5 --progress results/prefill_progress.json --out calibration/pace_gpu.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

from ._vllm_common import (
    build_llm,
    engine_core,
    env_provenance,
    native_max_pos,
    random_token_ids,
    rope_overrides,
)
from ._yaml_merge import merge_into_yaml, run_meta

DEFAULT_SIZES = "1024,2048,4096,8192,16384,32768,65536,131072,204800"


def fit_power_law(ns: list[float], ts: list[float]) -> tuple[float, float, float]:
    """Least squares in log-log: log t = log a + b log n. Returns (a, b, r2)."""
    import math
    xs = [math.log(n) for n in ns]
    ys = [math.log(t) for t in ts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    la = my - b * mx
    ss_res = sum((y - (la + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return math.exp(la), b, 1 - ss_res / ss_tot if ss_tot else 1.0


def fit_quadratic(ns: list[float], ts: list[float]) -> tuple[float, float, float]:
    """t = c0 + c1*n + c2*n^2, least squares weighted by 1/t so every decade counts
    equally. Physically: c1 is the linear (MLP + KV write) cost per token, c2 the
    attention cost per token pair; c1/c2 is the length at which they are equal."""
    import numpy as np
    n = np.asarray(ns, float)
    t = np.asarray(ts, float)
    A = np.stack([np.ones_like(n), n, n * n], 1)
    w = 1 / t
    c, *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)
    return float(c[0]), float(c[1]), float(c[2])


def _time_one(llm, ids: list[int], sp) -> float:
    from vllm import TokensPrompt
    t0 = time.perf_counter()
    out = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    assert len(out[0].outputs[0].token_ids) >= 1
    return dt


def run(a) -> dict:
    from vllm import SamplingParams

    sizes = [int(s) for s in a.sizes.split(",")]
    want = max(sizes) + 64
    native = native_max_pos(a.model)
    overrides = rope_overrides(native, want)

    progress: dict = {}
    if a.progress and os.path.exists(a.progress):
        with open(a.progress) as f:
            progress = json.load(f)
        print(f"# resuming: have {sorted(int(k) for k in progress.get('points', {}))}")
    progress.setdefault("points", {})

    llm = build_llm(a.model, max_model_len=want, enable_prefix_caching=False,
                    gpu_memory_utilization=a.gpu_memory_utilization,
                    max_num_batched_tokens=a.max_num_batched_tokens or None,
                    extra_hf_overrides=overrides)
    core = engine_core(llm)
    sched = core.vllm_config.scheduler_config
    vocab = core.vllm_config.model_config.get_vocab_size()
    sp = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)

    # warm-up: compile graphs, touch the allocator
    for _ in range(2):
        _time_one(llm, random_token_ids(256, vocab, 999), sp)

    # constant overhead: a prompt too small for prefill to matter
    ovh = statistics.median(_time_one(llm, random_token_ids(16, vocab, 7 + i), sp)
                            for i in range(a.reps))
    progress["overhead_s"] = ovh

    for n in sizes:
        if str(n) in progress["points"]:
            continue
        reps = []
        for i in range(a.reps):
            ids = random_token_ids(n, vocab, seed=n * 100 + i)   # fresh ids each rep: no cache help
            reps.append(_time_one(llm, ids, sp))
        progress["points"][str(n)] = {"n": n, "reps_s": reps, "median_s": statistics.median(reps),
                                      "min_s": min(reps)}
        print(f"# n={n:>7}  median {statistics.median(reps):8.3f} s  min {min(reps):8.3f} s  "
              f"({n/statistics.median(reps)/1e3:7.1f} k tok/s)", flush=True)
        if a.progress:
            with open(a.progress, "w") as f:
                json.dump(progress, f, indent=1)

    progress["native_max_pos"] = native
    progress["overrides"] = overrides
    progress["max_num_batched_tokens"] = int(sched.max_num_batched_tokens)
    progress["max_num_seqs"] = int(sched.max_num_seqs)
    progress["env"] = env_provenance()
    if a.progress:
        with open(a.progress, "w") as f:
            json.dump(progress, f, indent=1)
    return fits_from_progress(progress)


def fits_from_progress(progress: dict) -> dict:
    """Everything derived from the raw points. `--refit` re-runs only this."""
    pts = sorted(progress["points"].values(), key=lambda p: p["n"])
    ns = [p["n"] for p in pts]
    ts = [p["median_s"] for p in pts]
    ovh = progress["overhead_s"]
    a_raw, b_raw, r2_raw = fit_power_law(ns, ts)
    ts_c = [max(t - ovh, 1e-6) for t in ts]
    a_c, b_c, r2_c = fit_power_law(ns, ts_c)
    c0, c1, c2 = fit_quadratic(ns, ts)
    for p_, n, t in zip(pts, ns, ts, strict=True):
        p_["resid_powerlaw_pct"] = (a_raw * n ** b_raw / t - 1) * 100
        p_["resid_quadratic_pct"] = ((c0 + c1 * n + c2 * n * n) / t - 1) * 100
    return {
        "points": pts, "overhead_s": ovh,
        "fit_raw": (a_raw, b_raw, r2_raw), "fit_minus_overhead": (a_c, b_c, r2_c),
        "fit_quadratic": (c0, c1, c2),
        "max_abs_resid_powerlaw_pct": max(abs(p_["resid_powerlaw_pct"]) for p_ in pts),
        "max_abs_resid_quadratic_pct": max(abs(p_["resid_quadratic_pct"]) for p_ in pts),
        "native_max_pos": progress.get("native_max_pos"), "overrides": progress.get("overrides"),
        "max_num_batched_tokens": progress.get("max_num_batched_tokens"),
        "max_num_seqs": progress.get("max_num_seqs"), "env": progress.get("env", {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="server_gpu",
                    help="key under prefill: (cost.recompute_time device name)")
    ap.add_argument("--sizes", default=DEFAULT_SIZES)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-num-batched-tokens", type=int, default=0,
                    help="chunked-prefill chunk; 0 = vLLM default (recorded in the YAML)")
    ap.add_argument("--progress", default="", help="JSON checkpoint for restartability")
    ap.add_argument("--out", default="-", help="YAML path to MERGE into, or - for stdout")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no GPU)")
    ap.add_argument("--refit", action="store_true",
                    help="no GPU: rebuild the YAML section from the raw points in --progress")
    a = ap.parse_args()

    if a.dry_run:
        sizes = [int(s) for s in a.sizes.split(",")]
        print(f"model={a.model} sizes={sizes} reps={a.reps} max_model_len={max(sizes)+64}")
        print(f"rope overrides for {max(sizes)+64}: {rope_overrides(native_max_pos(a.model), max(sizes)+64)}")
        return

    if a.refit:
        with open(a.progress) as f:
            progress = json.load(f)
        if "env" not in progress and a.out != "-" and os.path.exists(a.out):
            # raw points written by an earlier version of this tool: take the run's
            # provenance from the section it wrote, so the refit cites the same GPU run
            import yaml
            with open(a.out) as f:
                old = (yaml.safe_load(f) or {}).get("prefill", {}).get(a.device, {})
            progress["env"] = {"gpu": old.get("gpu"), "vllm": old.get("vllm"),
                               "torch": None, "cuda": None, "node": None, "slurm_job": None}
            progress["native_max_pos"] = old.get("native_max_position_embeddings")
            progress["overrides"] = old.get("hf_overrides")
            progress["max_num_batched_tokens"] = old.get("chunked_prefill_max_num_batched_tokens")
        r = fits_from_progress(progress)
    else:
        r = run(a)
    ar, br, r2r = r["fit_raw"]
    c0, c1, c2 = r["fit_quadratic"]
    ac, bc, r2c = r["fit_minus_overhead"]
    doc = {
        "meta": run_meta("prefill_bench", model=a.model, reps=a.reps, refit=a.refit, **r["env"]),
        "prefill": {
            a.device: {
                "a": float(f"{ar:.4g}"), "b": float(f"{br:.4g}"), "r2_loglog": float(f"{r2r:.5f}"),
                "fit": "least squares on log(median_s) vs log(n) over the raw points; "
                       "t includes one decode step + engine overhead, as a real recompute does",
                "max_abs_residual_pct": float(f"{r['max_abs_resid_powerlaw_pct']:.3g}"),
                "fit_minus_overhead": {"a": float(f"{ac:.4g}"), "b": float(f"{bc:.4g}"),
                                       "r2_loglog": float(f"{r2c:.5f}"),
                                       "overhead_s": float(f"{r['overhead_s']:.4g}")},
                "fit_quadratic": {
                    "c0": float(f"{c0:.4g}"), "c1": float(f"{c1:.4g}"), "c2": float(f"{c2:.4g}"),
                    "form": "t = c0 + c1*n + c2*n^2 (seconds); 1/c1 = linear-regime tok/s; "
                            "c1/c2 = length where attention cost equals the linear cost",
                    "linear_regime_tok_per_s": float(f"{1 / c1:.4g}") if c1 > 0 else None,
                    "crossover_n": float(f"{c1 / c2:.4g}") if c2 > 0 else None,
                    "max_abs_residual_pct": float(f"{r['max_abs_resid_quadratic_pct']:.3g}"),
                },
                "which_fit": ("cost.recompute_time() consumes a,b. If max_abs_residual_pct of the "
                              "power law is large and the quadratic's is small, the power law is "
                              "misspecified for this GPU and the cost model should take the "
                              "quadratic -- a decision for the simulator owner, recorded here."),
                "gpu": r["env"]["gpu"], "model": a.model, "vllm": r["env"]["vllm"],
                "method": f"LLM.generate, one request, max_tokens=1, prefix caching OFF, "
                          f"median of {a.reps} reps with fresh random token ids per rep",
                "chunked_prefill_max_num_batched_tokens": r["max_num_batched_tokens"],
                "native_max_position_embeddings": r["native_max_pos"],
                "hf_overrides": r["overrides"] or None,
                "note_on_overrides": (
                    "Prompts beyond the model's native window use YaRN rope scaling so the "
                    "engine accepts them. Prefill FLOPs and memory traffic are identical under "
                    "any rope scaling, so the timing is valid; the generated token is not "
                    "meaningful and is discarded.") if r["overrides"] else None,
                "raw_points": [{"n": p["n"], "median_s": float(f"{p['median_s']:.5g}"),
                                "min_s": float(f"{p['min_s']:.5g}"),
                                "reps_s": [float(f"{x:.5g}") for x in p["reps_s"]],
                                "tok_per_s": float(f"{p['n']/p['median_s']:.5g}"),
                                "resid_powerlaw_pct": float(f"{p['resid_powerlaw_pct']:.3g}"),
                                "resid_quadratic_pct": float(f"{p['resid_quadratic_pct']:.3g}")}
                               for p in r["points"]],
            }
        },
    }
    merge_into_yaml(a.out, doc, section_comment=(
        f"# prefill.{a.device} MEASURED by edgekv.calib.prefill_bench -- do not hand-edit."))
    print(f"# fit raw: t = {ar:.4g} * n^{br:.4f}  (r2 {r2r:.4f}, max |resid| "
          f"{r['max_abs_resid_powerlaw_pct']:.0f}%);  minus overhead {r['overhead_s']*1e3:.1f} ms: "
          f"t = {ac:.4g} * n^{bc:.4f} (r2 {r2c:.4f})")
    print(f"# quadratic: t = {c0:.3g} + {c1:.3g} n + {c2:.3g} n^2  (max |resid| "
          f"{r['max_abs_resid_quadratic_pct']:.1f}%, linear regime {1/c1:.0f} tok/s, "
          f"crossover {c1/c2:.0f} tokens)")


if __name__ == "__main__":
    main()
