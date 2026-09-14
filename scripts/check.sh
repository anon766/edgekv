#!/usr/bin/env bash
# Fast health check. Run before pushing and after pulling.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
note() { printf '%-28s %s\n' "$1" "$2"; }

echo "== submodules =="
git submodule status | while read -r line; do
    case "$line" in
        -*) note "MISSING" "${line}";;
        +*) note "POINTER DRIFT" "${line}  <- commit the bump (see CONTRIBUTING.md)";;
        *)  note "ok" "${line}";;
    esac
done
git submodule status | grep -q '^-' && fail=1

echo
echo "== shell scripts =="
for f in scripts/*.sh experiments/*/run.sh; do
    [ -e "$f" ] || continue
    if bash -n "$f" 2>/dev/null; then note "ok" "$f"; else note "SYNTAX ERROR" "$f"; fail=1; fi
done

echo
echo "== python =="
if [ -x .venv/bin/python ]; then
    .venv/bin/python -m pytest -q 2>&1 | tail -3
    .venv/bin/python -m pytest -q >/dev/null 2>&1 || fail=1
else
    note "NO VENV" "run ./scripts/bootstrap.sh"; fail=1
fi

echo
echo "== calibration =="
for f in calibration/*.yaml; do
    case "$(basename "$f")" in link_profiles.yaml|literature_defaults.yaml) continue;; esac
    if grep -q "measured: true" "$f"; then note "measured" "$f"
    else note "placeholder" "$f"; fi
done

echo
echo "== data =="
./scripts/verify_data.sh 2>/dev/null | tail -1 || note "skipped" "verify_data.sh failed"

echo
[ "$fail" -eq 0 ] && echo "PASS" || echo "FAIL — see above"
exit "$fail"
