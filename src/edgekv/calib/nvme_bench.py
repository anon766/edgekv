"""NVMe bandwidth for the edge_cpu/edge_gpu NVMe tier. No GPU, no root.

Measures sequential and 4K-random reads with O_DIRECT, bypassing the page cache.

WHY O_DIRECT MATTERS HERE: DUAL-BLADE (arXiv 2604.26557) is entirely about the page
cache thrashing under memory pressure on edge devices, which is exactly our
`edge_cpu` condition. A benchmark that reads through the page cache would report
DRAM bandwidth and make the NVMe tier look free — flattering every offload policy
and erasing the effect E2 is trying to find. If O_DIRECT is unavailable we say so in
the output rather than silently reporting a cached number.

    python -m edgekv.calib.nvme_bench --dir /path/on/target/device --mb 512
"""
from __future__ import annotations

import argparse
import os
import platform
import random
import subprocess
import sys
import time

BLOCK = 4096

# Filesystems that live in RAM. Benchmarking one of these reports DRAM bandwidth
# under an NVMe label -- a silent, plausible-looking wrong number, which is the
# worst kind. Caught the hard way: the session scratchpad on this project is tmpfs,
# and the first run reported 4.3 GB/s 4K-random at 0.9 us/op. Real NVMe at queue
# depth 1 is tens of microseconds per 4K read.
RAM_FILESYSTEMS = {"tmpfs", "ramfs", "devtmpfs"}


def _fstype(path: str) -> str:
    try:
        out = subprocess.run(["df", "--output=fstype", path],
                             capture_output=True, text=True, check=True).stdout
        return out.splitlines()[-1].strip()
    except Exception:
        return "unknown"


def _write_testfile(path: str, nbytes: int) -> float:
    buf = os.urandom(1 << 20)
    t0 = time.perf_counter()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        for _ in range(nbytes >> 20):
            os.write(fd, buf)
        os.fsync(fd)          # without this we time the page cache, not the device
    finally:
        os.close(fd)
    return nbytes / (time.perf_counter() - t0)


def _open_direct(path: str) -> tuple[int, bool]:
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT), True
    except (AttributeError, OSError):
        return os.open(path, os.O_RDONLY), False


def _seq_read(path: str, nbytes: int) -> tuple[float, bool]:
    fd, direct = _open_direct(path)
    chunk = 1 << 20
    buf = memoryview(bytearray(chunk))       # O_DIRECT needs an aligned buffer
    try:
        t0 = time.perf_counter()
        got = 0
        while got < nbytes:
            n = os.preadv(fd, [buf], got)
            if not n:
                break
            got += n
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
    return got / dt, direct


def _rand_read(path: str, nbytes: int, n_ops: int, seed: int) -> tuple[float, float, bool]:
    fd, direct = _open_direct(path)
    buf = memoryview(bytearray(BLOCK))
    rng = random.Random(seed)
    maxoff = (nbytes - BLOCK) // BLOCK
    offs = [rng.randrange(maxoff) * BLOCK for _ in range(n_ops)]
    try:
        t0 = time.perf_counter()
        for off in offs:
            os.preadv(fd, [buf], off)
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
    return (n_ops * BLOCK) / dt, dt / n_ops, direct


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=".", help="directory on the device under test")
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--ops", type=int, default=20000, help="4K random reads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="-")
    ap.add_argument("--allow-ram-fs", action="store_true",
                    help="permit benchmarking a tmpfs/ramfs path (records it in the output)")
    a = ap.parse_args()

    fstype = _fstype(a.dir)
    if fstype in RAM_FILESYSTEMS and not a.allow_ram_fs:
        sys.exit(
            f"refusing to run: {a.dir} is {fstype}, which lives in RAM.\n"
            f"This would report DRAM bandwidth as NVMe -- pass --dir pointing at the "
            f"real device (e.g. somewhere under $HOME), or --allow-ram-fs if you "
            f"genuinely want to characterise a RAM-backed tier."
        )

    nbytes = a.mb << 20
    path = os.path.join(a.dir, f".edgekv_nvme_bench_{os.getpid()}")
    try:
        write_bw = _write_testfile(path, nbytes)
        seq_bw, d1 = _seq_read(path, nbytes)
        rnd_bw, rnd_lat, d2 = _rand_read(path, nbytes, a.ops, a.seed)
    finally:
        if os.path.exists(path):
            os.unlink(path)

    direct = d1 and d2
    doc = f"""# MEASURED by edgekv.calib.nvme_bench — do not hand-edit.
meta:
  measured: true
  machine: "{platform.node()}"
  os: "{platform.platform()}"
  measured_on: "{time.strftime('%Y-%m-%d')}"
  o_direct: {str(direct).lower()}   # false => numbers include page cache, DO NOT TRUST
  fstype: "{fstype}"          # a RAM filesystem here means these are NOT device numbers
  device_backed: {str(fstype not in RAM_FILESYSTEMS).lower()}
  method: "{a.mb} MiB file, 1 MiB sequential reads, {a.ops} x 4 KiB random reads"
tiers:
  edge_nvme:
    read_bw: {seq_bw:.4g}
    write_bw: {write_bw:.4g}
    read_bw_4k_random: {rnd_bw:.4g}
    latency_s: {rnd_lat:.3e}
"""
    if a.out == "-":
        print(doc, end="")
    else:
        with open(a.out, "w") as f:
            f.write(doc)
        print(f"wrote {a.out}")
    if not direct:
        print("# WARNING: O_DIRECT unavailable — read numbers may be page-cache, not device")
    print(f"# seq read {seq_bw/1e9:.2f} GB/s  write {write_bw/1e9:.2f} GB/s  "
          f"4K-rand {rnd_bw/1e6:.0f} MB/s ({rnd_lat*1e6:.1f} us/op)")


if __name__ == "__main__":
    main()
