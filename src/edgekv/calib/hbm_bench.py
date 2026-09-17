"""HBM<->DRAM copy bandwidth for the `server_hbm <-> server_dram` tier pair.

Measures a real `torch` copy of a large tensor in both directions, with the host
buffer pinned (page-locked, DMA-able: what LMCache/vLLM CPU offload uses) and
pageable (an ordinary `torch.empty()` on the host, which the driver must stage
through a bounce buffer). Best of N, so the number is what the hardware can deliver
rather than what it delivers while sharing a node.

The literature default for `server_dram` is a PCIe spec-sheet figure. A measured
copy includes the driver, the staging copy for pageable memory and whatever the
node's actual PCIe/NVLink topology is, and is materially lower. That gap is the
point: `server_dram` read/write bandwidth is the cost of a demote in the simulator.

    python -m edgekv.calib.hbm_bench --out calibration/pace_gpu.yaml   # merges
    python -m edgekv.calib.hbm_bench --mb 1024 --reps 7                 # stdout

Mirrors edgekv.calib.mem_bench in shape; `--out` MERGES into an existing YAML (the
other GPU benchmarks write to the same file) rather than overwriting it.
"""
from __future__ import annotations

import argparse
import platform
import time

from ._yaml_merge import merge_into_yaml, run_meta


def _best(fn, reps: int, sync) -> float:
    best = float("inf")
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        best = min(best, time.perf_counter() - t0)
    return best


def _one_size(n: int, reps: int) -> dict:
    """Four directions at one buffer size. A function, not a loop body, so each
    size's tensors are dropped before the next is allocated."""
    import torch

    dev = torch.device("cuda:0")
    sync = torch.cuda.synchronize
    gpu = torch.empty(n, dtype=torch.uint8, device=dev)
    gpu.fill_(1)
    pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    pageable = torch.empty(n, dtype=torch.uint8)
    pageable.fill_(1)  # fault the pages in; an untouched host buffer is not a fair copy

    # warm each path once so the driver's first-touch cost is not in the timing
    pinned.copy_(gpu); gpu.copy_(pinned); pageable.copy_(gpu); gpu.copy_(pageable)
    sync()
    row = {
        "mb": n >> 20,
        "d2h_pinned":   n / _best(lambda: pinned.copy_(gpu), reps, sync),
        "h2d_pinned":   n / _best(lambda: gpu.copy_(pinned), reps, sync),
        "d2h_pageable": n / _best(lambda: pageable.copy_(gpu), reps, sync),
        "h2d_pageable": n / _best(lambda: gpu.copy_(pageable), reps, sync),
    }
    torch.cuda.empty_cache()
    return row


def bench(mb: int, reps: int, sizes_mb: list[int]) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("hbm_bench: no CUDA device visible -- run on a GPU node")
    rows = [_one_size(size << 20, reps) for size in sizes_mb]

    # The headline is the largest size: KV offload moves whole blocks, hundreds of MB
    # at a time, and small copies are dominated by launch latency.
    head = rows[-1]
    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "headline_mb": head["mb"],
        "rows": rows,
        "headline": head,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mb", type=int, default=1024, help="largest buffer, MiB (headline)")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default="-", help="YAML path to MERGE into, or - for stdout")
    a = ap.parse_args()

    sizes = sorted({64, 256, a.mb})
    r = bench(a.mb, a.reps, sizes)
    h = r["headline"]

    # server_dram read_bw = what the GPU can pull *out of* DRAM (host->device),
    # write_bw = what it can push *into* DRAM (device->host). Pinned is the number
    # the simulator uses -- every real offload stack pins -- pageable is kept next to
    # it so a reader can see what an unpinned path would cost.
    doc = {
        "meta": run_meta(
            "hbm_bench",
            method=f"best-of-{a.reps} torch.Tensor.copy_ on a {a.mb} MiB uint8 buffer, "
                   f"cuda:0 <-> host, torch.cuda.synchronize() bracketed",
            gpu=r["gpu"], torch=r["torch"], cuda=r["cuda"], node=platform.node(),
        ),
        "tiers": {
            "server_dram": {
                "read_bw": float(f"{h['h2d_pinned']:.4g}"),
                "write_bw": float(f"{h['d2h_pinned']:.4g}"),
                "latency_s": 1.0e-5,   # order of a cudaMemcpy launch; not measured here
                "pinned": True,
                "pageable_read_bw": float(f"{h['h2d_pageable']:.4g}"),
                "pageable_write_bw": float(f"{h['d2h_pageable']:.4g}"),
                "raw_bytes_per_s": [
                    {k: (v if k == "mb" else float(f"{v:.4g}")) for k, v in row.items()}
                    for row in r["rows"]
                ],
            }
        },
    }
    merge_into_yaml(a.out, doc, section_comment=(
        "# tiers.server_dram MEASURED by edgekv.calib.hbm_bench -- do not hand-edit.\n"
        "# read_bw = host->device pinned, write_bw = device->host pinned (bytes/s)."))
    print(f"# {r['gpu']}: pinned  H2D {h['h2d_pinned']/1e9:.1f} GB/s  D2H {h['d2h_pinned']/1e9:.1f} GB/s"
          f" | pageable H2D {h['h2d_pageable']/1e9:.1f}  D2H {h['d2h_pageable']/1e9:.1f} GB/s")


if __name__ == "__main__":
    main()
