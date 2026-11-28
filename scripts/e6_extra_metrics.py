"""Summarize completed E6 attempts on PACE. Pass the campaign tag as the argument."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys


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
    ok = [r for r in rows if r["status"] == "ok"]
    timed = [r["first_token_ms"] for r in ok if r.get("first_token_ms") is not None]
    passed = sum(ms <= 1000 for ms in timed)
    reusable_s = [
        r["first_token_ms"] / 1000 for r in ok
        if (r.get("round_idx") or 0) > 0 and (r.get("expected_prefix_tokens") or 0) > 0
        and r.get("first_token_ms") is not None
    ]
    reusable_total = sum(1 for r in rows if (r.get("round_idx") or 0) > 0
                         and (r.get("expected_prefix_tokens") or 0) > 0)
    reusable_met = sum(seconds <= 1 for seconds in reusable_s)
    missed = [max(0, r["expected_prefix_tokens"] - r["server_cached_prompt_tokens"])
              for r in ok if r.get("expected_prefix_tokens") is not None
              and r.get("server_cached_prompt_tokens") is not None]
    uncached = [r["server_uncached_prompt_tokens"] for r in ok
                if r.get("server_uncached_prompt_tokens") is not None]
    return dict(run=directory.name, arm=run["arm"], gap=run["regime"],
                sessions=run["sessions"], max_tokens=run["max_tokens"],
                manifest_status=manifest["status"], runner_rc=run["simdrive_rc"],
                requests=len(rows), errors=len(rows)-len(ok), wall_s=wall,
                successes_missing_ttft=len(ok)-len(timed), met_1s=passed,
                goodput_1s_req_s=passed/wall if len(timed)==len(ok) else None,
                reusable_returns_total=reusable_total, reusable_met_1s=reusable_met,
                reusable_goodput_1s_per_min=60 * reusable_met / wall,
                reusable_met_1s_pct=100 * reusable_met / reusable_total if reusable_total else None,
                reusable_returns_timed=len(reusable_s),
                reusable_ttft_p50_s=median(reusable_s) if reusable_s else None,
                reusable_ttft_mean_s=mean(reusable_s) if reusable_s else None,
                cache_counts_observed=len(missed),
                estimated_recomputed_prefix_tok_s=sum(missed)/wall if len(missed)==len(ok) else None,
                uncached_prompt_tok_s=sum(uncached)/wall if len(uncached)==len(ok) else None,
                gpu_busy_s=None, capacity_req_per_gpu_busy_s=None)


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
