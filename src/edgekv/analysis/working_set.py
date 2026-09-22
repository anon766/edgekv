"""F-2: measure AgentX's working set to choose the E2 capacity axis.

WHY THIS EXISTS. E0 showed the cost of picking round numbers: SLICE[H]'s deficit
versus LRU shrank from -4.5% at 20k blocks to -1.0% at 50k, not because the policy
got better but because the cache stopped being contended. A sweep whose capacity
points sit above the knee spends most of its cells reporting "no difference" for
reasons that have nothing to do with the edge.

So we measure the miss-ratio curve first and place the capacity axis on the steep
part, where policy choice can actually express itself.

    .venv/bin/python -m edgekv.analysis.working_set --sessions 120

Policy-independent in the sense that matters: LRU only, no policy comparison. This
is characterization, and it may run before docs/00-hypothesis.md is frozen.
"""
from __future__ import annotations

import argparse
import json
import time

from ..traces.agentx_bridge import load_events, upstream_cache


def miss_ratio_curve(events, block_size: int, caps: list[int]) -> list[dict]:
    """Hit rate vs capacity under LRU-leaf. One full replay per capacity."""
    rows = []
    for cap in caps:
        c = upstream_cache(cap, block_size)
        t0 = time.time()
        hit = req = 0
        for (t, si, chain, _intok, _api) in events:
            k = c.lp(chain)
            hit += k
            req += len(chain)
            c.touch(chain, k, t)
            c.insert(chain, k, t, si)
        rows.append({
            "cap_blocks": cap,
            "cap_tokens": cap * block_size,
            "hit_rate": hit / max(1, req),
            "evictions": c.evictions,
            "blocked": c.blocked,
            "sec": round(time.time() - t0, 1),
        })
        r = rows[-1]
        print(f"  cap={cap:>8}  {r['cap_tokens']/1e6:>6.1f}M tok  "
              f"hit={100*r['hit_rate']:>6.2f}%  evict={r['evictions']:>9}  "
              f"{r['sec']:>5.1f}s", flush=True)
    return rows


def unique_blocks(events) -> int:
    """Total distinct blocks referenced — the infinite-cache footprint."""
    seen = set()
    for (_t, _si, chain, _i, _a) in events:
        seen.update(chain)
    return len(seen)


def knee(rows: list[dict]) -> list[dict]:
    """Marginal hit rate per doubling of capacity.

    The steep region is where an eviction policy has room to matter; above it every
    policy converges on the same answer and the comparison is uninformative.
    """
    out = []
    for a, b in zip(rows, rows[1:]):
        doublings = (b["cap_blocks"] / a["cap_blocks"]).bit_length() if False else None
        import math
        doublings = math.log2(b["cap_blocks"] / a["cap_blocks"])
        out.append({
            "from": a["cap_blocks"], "to": b["cap_blocks"],
            "d_hit_per_doubling": (b["hit_rate"] - a["hit_rate"]) / max(doublings, 1e-9),
        })
    return out


def kv_geometry() -> dict[str, dict]:
    """KV bytes/token per model, preferring MEASURED values over config-derived ones.

    The miss-ratio curve itself is in blocks and hit rates and is model-independent;
    only the byte axis depends on this. So a correction here rescales the plot without
    invalidating the measurement -- which is exactly what happened on 2026-09-22, when
    E1 measured Qwen2.5-7B at 57,344 B/token against the 131,072 this file previously
    assumed for Llama-3.1-8B.

    Both are correct for their own model. The spread is the point: comparable 7-8B
    models differ by 2.3x in KV footprint, so where a device sits on the curve depends
    on which model it runs. E2 must state the model alongside any capacity.
    """
    import pathlib

    import yaml

    out = {}
    calib = pathlib.Path(__file__).resolve().parents[3] / "calibration"
    for f in sorted(calib.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text()) or {}
        for name, m in (doc.get("models") or {}).items():
            bpt = m.get("kv_bytes_per_token")
            if bpt and (doc.get("meta") or {}).get("measured"):
                out[name] = {"bytes_per_token": int(bpt), "measured": True, "source": f.name}
    # Config-derived fallbacks, kept so the byte axis works before a model is measured.
    out.setdefault("llama-3.1-8b", {"bytes_per_token": 131072, "measured": False,
                                    "source": "config-derived (2*32L*8kvh*128d*2B)"})
    out.setdefault("qwen2.5-7b", {"bytes_per_token": 57344, "measured": False,
                                  "source": "config-derived"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=120)
    ap.add_argument("--window", type=float, default=7200.0)
    ap.add_argument("--caps", default="2000,4000,8000,12000,20000,30000,50000,80000,150000")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    ev, bs = load_events(a.sessions, a.window)
    uniq = unique_blocks(ev)
    print(f"sessions={a.sessions}  requests={len(ev)}  block_size={bs} tok")
    print(f"distinct blocks (infinite-cache footprint) = {uniq:,} "
          f"= {uniq*bs/1e6:.1f}M tokens\n")

    caps = [int(x) for x in a.caps.split(",")]
    rows = miss_ratio_curve(ev, bs, caps)

    print(f"\n{'from':>8} -> {'to':>8}   d(hit)/doubling")
    for k in knee(rows):
        print(f"{k['from']:>8} -> {k['to']:>8}   {100*k['d_hit_per_doubling']:>+6.2f} pt")

    geom = kv_geometry()
    print("\ncapacity in bytes, per model:")
    for name, g in geom.items():
        tag = "MEASURED" if g["measured"] else "config-derived"
        print(f"  {name}  ({g['bytes_per_token']:,} B/tok, {tag}, {g['source']})")
        for r in rows:
            print(f"    {r['cap_blocks']:>8} blocks = "
                  f"{r['cap_tokens']*g['bytes_per_token']/1e9:>7.1f} GB "
                  f"-> hit {100*r['hit_rate']:.2f}%")

    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"sessions": a.sessions, "window_s": a.window,
                       "block_size": bs, "n_requests": len(ev),
                       "distinct_blocks": uniq, "mrc": rows,
                       "knee": knee(rows),
                       "kv_geometry": kv_geometry()}, f, indent=2)
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
