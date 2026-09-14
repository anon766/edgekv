#!/usr/bin/env bash
# Set up a working checkout: submodules, patches, venv, deps.
# Idempotent — safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

echo "==> submodules"
git submodule update --init --recursive

echo "==> patches"
shopt -s nullglob
for p in patches/*.patch; do
    repo="third_party/$(basename "$p" .patch)"
    [ -d "$repo" ] || { echo "    skip $p (no $repo)"; continue; }
    if git -C "$repo" apply --check --reverse "$ROOT/$p" 2>/dev/null; then
        echo "    already applied: $p"
    else
        echo "    applying: $p"
        git -C "$repo" apply "$ROOT/$p"
    fi
done

echo "==> python env"
if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 .venv 2>/dev/null || uv venv .venv
    uv pip install --python .venv/bin/python -e '.[dev]'
else
    echo "    uv not found, falling back to venv+pip (install uv for speed: https://docs.astral.sh/uv/)"
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -e '.[dev]'
fi

cat <<'MSG'

==> done

  source .venv/bin/activate
  ./scripts/fetch_traces.sh     # ~1.1 GB
  ./scripts/verify_data.sh
  python -m pytest

Read docs/00-hypothesis.md first, then CONTRIBUTING.md.
MSG
