#!/usr/bin/env bash
# Download every artifact in data/manifest.yaml into data/.
# data/ is gitignored: never commit trace data, only the manifest.
set -euo pipefail
cd "$(dirname "$0")/.."

MANIFEST=data/manifest.yaml
[ -f "$MANIFEST" ] || { echo "missing $MANIFEST"; exit 1; }

python3 - "$MANIFEST" <<'PY'
import subprocess, sys, pathlib, yaml

manifest = yaml.safe_load(open(sys.argv[1]))
for a in manifest.get("artifacts", []):
    dest = pathlib.Path("data") / a["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"    have {dest}")
        continue
    url = a.get("url")
    if not url:
        print(f"[!] {a['name']}: no url yet — see 'how' field: {a.get('how','')}")
        continue
    print(f"==> {a['name']} -> {dest}")
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dest), url], check=True)
PY

echo
echo "==> now run ./scripts/verify_data.sh"
