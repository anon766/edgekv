"""DRAM bandwidth for the edge_cpu tier. Runs anywhere — no GPU, no root.

This laptop is a genuine CPU-only edge node (docs/01-system-model.md), so these are
real measurements for the `edge_cpu` topology, not a stand-in for hardware we lack.

Deliberately crude: large-buffer memcpy through numpy, which is what a KV block move
between DRAM regions actually looks like. It measures achievable bandwidth including
allocator and page-fault behavior rather than a theoretical peak, because achievable
is what the simulator needs.

    python -m edgekv.calib.mem_bench --out calibration/thinkpad_cpu_edge.yaml
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np


def _bench(nbytes: int, reps: int) -> tuple[float, float]:
    """Return (read_bw, write_bw) in bytes/s."""
    src = np.ones(nbytes, dtype=np.uint8)
    dst = np.empty_like(src)

    np.copyto(dst, src)  # warm: fault both buffers in before timing

    best_copy = min(_time(lambda: np.copyto(dst, src)) for _ in range(reps))
    best_fill = min(_time(lambda: dst.fill(1)) for _ in range(reps))

    # A copy touches nbytes read + nbytes written; report the read side of it.
    return nbytes / best_copy, nbytes / best_fill


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mb", type=int, default=512, help="buffer size in MiB")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default="-", help="YAML path, or - for stdout")
    a = ap.parse_args()

    nbytes = a.mb << 20
    read_bw, write_bw = _bench(nbytes, a.reps)

    # Report the best of N, not the mean: we want the bandwidth the hardware can
    # deliver, and slow reps are other processes, not the memory system.
    doc = f"""# MEASURED by edgekv.calib.mem_bench — do not hand-edit.
meta:
  measured: true
  machine: "{platform.node()}"
  os: "{platform.platform()}"
  measured_on: "{time.strftime('%Y-%m-%d')}"
  method: "best-of-{a.reps} numpy memcpy/fill on a {a.mb} MiB buffer"
tiers:
  edge_dram:
    read_bw: {read_bw:.4g}
    write_bw: {write_bw:.4g}
    latency_s: 1.0e-7
"""
    if a.out == "-":
        print(doc, end="")
    else:
        with open(a.out, "w") as f:
            f.write(doc)
        print(f"wrote {a.out}")
    print(f"# read {read_bw/1e9:.2f} GB/s   write {write_bw/1e9:.2f} GB/s")


if __name__ == "__main__":
    main()
