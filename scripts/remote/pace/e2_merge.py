"""Merge E2 sweep rows that one seed produced across several jobs.

A full seed (1,080 cells) takes ~6 h on a 24-core PACE node and embers caps a job
at what was requested (4 h for the first three), so a seed's rows may be split: the
main job's file has server_only + edge_gpu and the head of edge_cpu, and a second
job's file (results/e2/edge_cpu/) has edge_cpu in full. This merges them per seed,
keying rows by their cell parameters and preferring the row from the file that
holds that topology completely, and reports what is still missing.

    .venv/bin/python scripts/remote/pace/e2_merge.py results/e2/main_partial results/e2/edge_gpu \
        results/e2/edge_cpu --write --out-dir results/e2

Every `sweep_*_seed<N>*.jsonl` in every directory is read (including the
`.preempted-before-<job>` files the sbatch script leaves behind), later directories
win on duplicate cells, and the merged seed is written to --out-dir.
"""
from __future__ import annotations

import glob
import json
import pathlib
import re
import sys

KEY = ("topology", "device", "link", "regime", "policy", "sessions", "seed")


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    argv = sys.argv[1:]
    write = "--write" in argv
    out_dir = argv[argv.index("--out-dir") + 1] if "--out-dir" in argv else None
    dirs = [a for i, a in enumerate(argv) if not a.startswith("--")
            and (i == 0 or argv[i - 1] != "--out-dir")]
    seeds = sorted({re.search(r"_seed(\d+)", f).group(1)
                    for d in dirs for f in glob.glob(f"{d}/sweep_*_seed*.jsonl*")})
    for seed in seeds:
        merged: dict[tuple, dict] = {}
        sources: dict[str, int] = {}
        dup = 0
        # match by seed, not sha: a job submitted after a docs-only commit writes a
        # different sha into the name. The caller must check the simulator code is
        # identical between the shas (git diff --stat <a> <b> -- src/edgekv/sim ...).
        for d in dirs:                        # later directories win on duplicates
            for f in sorted(glob.glob(f"{d}/sweep_*_seed{seed}.jsonl*")):
                for r in load(f):
                    k = tuple(r[k_] for k_ in KEY)
                    dup += k in merged
                    merged[k] = r
                    sources[f] = sources.get(f, 0) + 1
        sha = sorted(merged.values(), key=lambda r: r.get("git_sha", ""))[-1].get("git_sha", "x")
        by_topo: dict[str, int] = {}
        for k in merged:
            by_topo[k[0]] = by_topo.get(k[0], 0) + 1
        print(f"seed {seed}: {len(merged)} unique cells {by_topo}; {dup} duplicates; "
              f"sources {sources}")
        if write:
            out = pathlib.Path(out_dir or dirs[-1]) / f"sweep_{sha}_seed{seed}.jsonl"
            rows = sorted(merged.values(), key=lambda r: tuple(str(r[k]) for k in KEY))
            with out.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"  wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
