#!/usr/bin/env bash
# E0: reproduce third_party/agentic-kv-cache's published results on our machine.
# CPU-only. First run downloads ~1.1 GB and takes a while.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$(pwd)
SUB=../../third_party/agentic-kv-cache

[ -d "$SUB" ] || { echo "submodule missing — run ./scripts/bootstrap.sh"; exit 1; }
cd "$SUB"

echo "==> upstream venv"
[ -d .venv ] || make setup

echo "==> traces (~1.1 GB, cached after first run)"
make data

echo "==> reproducing"
make repro

echo "==> diff against upstream's committed results"
mkdir -p "$OUT/ours"
for f in results/*.txt; do
    cp "$f" "$OUT/ours/$(basename "$f")"
done
git diff --stat -- results/ || true

cat <<MSG

==> done. Our outputs: experiments/E0-replication/ours/
    'git -C third_party/agentic-kv-cache diff results/' shows any drift from upstream.
    Write up the comparison in result.md, then log it in docs/04-experiment-log.md.
MSG
