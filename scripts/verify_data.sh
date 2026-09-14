#!/usr/bin/env bash
# Check every downloaded artifact against the SHA256 in data/manifest.yaml.
# A run whose inputs are unverified is not evidence.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - data/manifest.yaml <<'PY'
import hashlib, pathlib, sys, yaml


def digest(p: pathlib.Path) -> str:
    """sha256 of a file, or a tree hash of a directory.

    A directory hashes as the sha256 of its sorted "<filehash>  <relpath>" lines, so
    a renamed or added file changes the digest. Needed because some artifacts arrive
    as directories (submodule-resident traces) rather than single files.
    """
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    lines = []
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        lines.append(f"{digest(f)}  {f.relative_to(p)}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


manifest = yaml.safe_load(open(sys.argv[1]))
bad = missing = unpinned = 0
for a in manifest.get("artifacts", []):
    # paths may escape data/ (submodule-resident traces) — resolve against it
    p = (pathlib.Path("data") / a["path"]).resolve()
    if not p.exists():
        print(f"MISSING   {a['name']}  ({p})"); missing += 1; continue
    got = digest(p)
    want = a.get("sha256")
    if not want:
        kind = "tree" if p.is_dir() else "file"
        print(f"UNPINNED  {a['name']}  actual sha256 ({kind}): {got}")
        print(f"          ^ paste this into data/manifest.yaml")
        unpinned += 1
    elif got == want:
        print(f"OK        {a['name']}")
    else:
        print(f"MISMATCH  {a['name']}\n          want {want}\n          got  {got}")
        bad += 1

print(f"\n{bad} mismatched, {missing} missing, {unpinned} unpinned")
if bad:
    print("STOP — do not run experiments on inputs that don't match the manifest.")
sys.exit(1 if bad else 0)
PY
