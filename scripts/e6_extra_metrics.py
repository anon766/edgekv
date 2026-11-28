"""Summarize completed E6 attempts on PACE. Pass the campaign tag as the argument."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edgekv.analysis.e6_metrics import request_metrics


def summarize(directory):
    run = json.loads((directory / "run.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "requests.jsonl.gz"
    with (gzip.open(path, "rt") if path.exists() else
          (directory / "requests.jsonl").open()) as stream:
        rows = [r for line in stream if line.strip() and
                (r := json.loads(line)).get("role", "agent") == "agent"
                and not r.get("warmup")]
    if not rows:
        raise ValueError("no measured requests")
    wall = max(r["complete_timestamp"] for r in rows) - min(r["submit_timestamp"] for r in rows)
    if wall <= 0:
        raise ValueError("invalid observation window")
    return dict(run=directory.name, arm=run["arm"], gap=run["regime"],
                sessions=run["sessions"], max_tokens=run["max_tokens"],
                manifest_status=manifest["status"], runner_rc=run["simdrive_rc"],
                requests=len(rows), errors=len(rows)-len(ok), wall_s=wall,
                **request_metrics(rows, wall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--root", type=Path, default=Path("results/raw/pace/runner"))
    args = parser.parse_args()
    writer = None
    skipped = False
    for directory in sorted(args.root.glob(f"{args.tag}_*")):
        if not directory.is_dir():
            continue
        try:
            row = summarize(directory)
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            print(f"{directory}: {exc}", file=sys.stderr)
            skipped = True
            continue
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    if writer is None:
        parser.exit(1, "No readable raw runs found. Run from the repo root or supply --root.\n")
    return int(skipped)


if __name__ == "__main__":
    sys.exit(main())
