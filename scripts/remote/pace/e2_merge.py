"""Merge E2 sweep rows that one seed produced across several jobs.

A full seed (1,080 cells) takes ~6 h on a 24-core PACE node and embers caps a job
at what was requested (4 h for the first three), so a seed's rows may be split: the
main job's file has server_only + edge_gpu and the head of edge_cpu, and a second
job's file (results/e2/edge_cpu/) has edge_cpu in full. This merges them per seed,
keying rows by their cell parameters and preferring the row from the file that
holds that topology completely, and reports what is still missing.

    .venv/bin/python scripts/remote/pace/e2_merge.py results/e2 results/e2/edge_cpu --write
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    main_dir, *extra_dirs = args
    files = sorted(glob.glob(f"{main_dir}/sweep_*_seed*.jsonl"))
    for main_file in files:
        m = re.search(r"sweep_(\w+)_seed(\d+)\.jsonl$", main_file)
        sha, seed = m.group(1), m.group(2)
        merged: dict[tuple, dict] = {}
        sources = {}
        # extra dirs first so their (complete) rows win over the main file's partial tail
        for d in extra_dirs:
            # match by seed, not sha: a job submitted after a docs-only commit writes a
            # different sha into the name. The caller must check the simulator code is
            # identical between the shas (git diff --stat <a> <b> -- src/edgekv/sim ...).
            for f in glob.glob(f"{d}/sweep_*_seed{seed}.jsonl"):
                for r in load(f):
                    merged[tuple(r[k] for k in KEY)] = r
                    sources[f] = sources.get(f, 0) + 1
        dup = 0
        for r in load(main_file):
            k = tuple(r[k_] for k_ in KEY)
            if k in merged:
                dup += 1
                continue
            merged[k] = r
        by_topo: dict[str, int] = {}
        for k in merged:
            by_topo[k[0]] = by_topo.get(k[0], 0) + 1
        print(f"seed {seed}: {len(merged)} unique cells {by_topo}; "
              f"{dup} duplicated rows dropped from the main file; extra sources {sources}")
        if write:
            out = pathlib.Path(main_dir) / f"sweep_{sha}_seed{seed}.jsonl"
            rows = sorted(merged.values(), key=lambda r: tuple(str(r[k]) for k in KEY))
            with out.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"  wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
