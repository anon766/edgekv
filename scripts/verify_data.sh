#!/usr/bin/env bash
# Check every downloaded artifact against the SHA256 in data/manifest.yaml.
# A run whose inputs are unverified is not evidence.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - data/manifest.yaml <<'PY'
import hashlib, pathlib, sys, yaml

manifest = yaml.safe_load(open(sys.argv[1]))
bad = missing = unpinned = 0
for a in manifest.get("artifacts", []):
    p = pathlib.Path("data") / a["path"]
    if not p.exists():
        print(f"MISSING   {a['name']}  ({p})"); missing += 1; continue
    want = a.get("sha256")
    if not want:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"UNPINNED  {a['name']}  actual sha256: {h}")
        print(f"          ^ paste this into data/manifest.yaml")
        unpinned += 1; continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h == want:
        print(f"OK        {a['name']}")
    else:
        print(f"MISMATCH  {a['name']}\n          want {want}\n          got  {h}")
        bad += 1

print(f"\n{bad} mismatched, {missing} missing, {unpinned} unpinned")
sys.exit(1 if bad else 0)
PY
