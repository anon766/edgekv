"""CacheScout mechanism proxy (E2 §5b.12): compare each proxy variant with the LRU variant that
has the SAME tiers, cell by cell, and draw fig14.

    python -m edgekv.analysis.cachescout_report --rows results/e2b --out experiments/E2-tier-sweep/figures

The proxy is NOT CacheScout (code unreleased): see src/edgekv/sim/policies/cachescout_proxy.py.
Pairing rule (the only fair one; hit rate is not comparable across different tier stacks):

    survival-score                          vs LRU-leaf                (eviction score alone)
    survival-score+local                    vs LRU-leaf+demote-local   (score + local spill)
    survival-score+local+learned-prefetch   vs LRU-leaf+demote-local   (… + learned JIT prefetch)
    survival-score+demote+learned-prefetch  vs LRU-leaf+demote         (score + offload across the link + prefetch)

and, for the control gate, survival-score vs LRU-leaf in `server_only` (the paper's setting).
Outputs: cachescout_proxy_v2.csv (one row per proxy cell, with its reference), and
fig14_cachescout_proxy_v2.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from edgekv.analysis.e2_report import C, DEVICE_LABEL, REGIME_LABEL, _frame  # noqa: E402

KEY = ["topology", "device", "link", "regime", "sessions", "seed", "cost_model"]
PAIR = {"survival-score": "LRU-leaf",
        "survival-score+local": "LRU-leaf+demote-local",
        "survival-score+local+learned-prefetch": "LRU-leaf+demote-local",
        "survival-score+demote+learned-prefetch": "LRU-leaf+demote"}
SHORT = {"survival-score": "score only\nvs LRU-leaf",
         "survival-score+local": "score +\nlocal spill\nvs LRU+\ndemote-local",
         "survival-score+local+learned-prefetch": "score + local\nspill + learned\nprefetch\nvs LRU+\ndemote-local",
         "survival-score+demote+learned-prefetch": "score + offload\nacross the link\n+ learned prefetch\nvs LRU+demote"}
COLOR = {"survival-score": C["violet"], "survival-score+local": C["aqua"],
         "survival-score+local+learned-prefetch": C["blue"], "survival-score+demote+learned-prefetch": C["orange"]}
DEV_ORDER = ["rtx3090_24g", "jetson_agx_64g", "a100_80g"]


def load(root: pathlib.Path):
    ref, prox = [], []
    for f in sorted(glob.glob(str(root / "*.jsonl"))):
        is_prox = "cachescout" in f
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("cost_model") != "v2" or r.get("seed") != 0:
                continue
            # default configuration only (same filter as e2_report's defaults)
            if (r.get("edge_nvme_bytes") not in (None, 1e12)) or (r.get("server_hbm_bytes") not in (None, 64e9)) \
               or (r.get("server_dram_bytes") not in (None, 512e9)) or float(r.get("arrival_window_s") or 7200) != 7200.0 \
               or float(r.get("edge_prefill_slowdown") or 1) != 1.0 or float(r.get("kv_bytes_scale") or 1) != 1.0 \
               or r.get("data_footprint") not in (None, "none", ""):
                continue
            r["_file"] = pathlib.Path(f).name
            (prox if is_prox and r["policy"] in PAIR else ref).append(r)
    ref = pd.DataFrame(ref).drop_duplicates(KEY + ["policy"], keep="last").set_index(KEY + ["policy"])
    prox = pd.DataFrame(prox).drop_duplicates(KEY + ["policy"], keep="last")
    return ref, prox


def pair_rows(ref: pd.DataFrame, prox: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in prox.iterrows():
        k = tuple(r[c] for c in KEY) + (PAIR[r["policy"]],)
        if k not in ref.index:
            continue
        b = ref.loc[k]
        out.append({**{c: r[c] for c in KEY}, "policy": r["policy"], "reference": PAIR[r["policy"]],
                    "hit_rate": r["hit_rate"], "ref_hit_rate": b["hit_rate"], "d_hit_pt": 100 * (r["hit_rate"] - b["hit_rate"]),
                    "ttft_mean": r["ttft_mean"], "ref_ttft_mean": b["ttft_mean"], "ratio_mean": r["ttft_mean"] / b["ttft_mean"],
                    "ttft_p50": r["ttft_p50"], "ref_ttft_p50": b["ttft_p50"], "ratio_p50": r["ttft_p50"] / b["ttft_p50"] if b["ttft_p50"] else np.nan,
                    "ttft_p95": r["ttft_p95"], "ref_ttft_p95": b["ttft_p95"], "ratio_p95": r["ttft_p95"] / b["ttft_p95"] if b["ttft_p95"] else np.nan,
                    "link_bytes": r["link_bytes"], "ref_link_bytes": b["link_bytes"], "promotions": r.get("promotions"),
                    "evictions": r.get("evictions"), "file": r["_file"]})
    return pd.DataFrame(out)


def fig14(df: pd.DataFrame, out: pathlib.Path, tag: str):
    """Left: hit-rate delta vs the matched LRU variant, per proxy, per device (40 sessions, edge
    topology, all links x regimes). Right: mean-TTFT ratio, same cells. A dot per cell."""
    d = df[(df.topology == "edge_gpu") & (df.sessions == 40)]
    pols = list(PAIR)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"wspace": 0.25})
    rng = np.random.default_rng(0)
    rows = []
    for i, pol in enumerate(pols):
        for j, dev in enumerate(DEV_ORDER):
            g = d[(d.policy == pol) & (d.device == dev)]
            if not len(g):
                continue
            x = i + (j - 1) * 0.26 + rng.uniform(-0.06, 0.06, len(g))
            ax.scatter(x, g.d_hit_pt, s=12, color=COLOR[pol], alpha=0.35 + 0.3 * j, edgecolors="none")
            ax.plot([i + (j - 1) * 0.26 - 0.1, i + (j - 1) * 0.26 + 0.1], [g.d_hit_pt.median()] * 2, color=C["ink"], lw=1.6)
            ax2.scatter(x, g.ratio_mean, s=12, color=COLOR[pol], alpha=0.35 + 0.3 * j, edgecolors="none")
            ax2.plot([i + (j - 1) * 0.26 - 0.1, i + (j - 1) * 0.26 + 0.1], [g.ratio_mean.median()] * 2, color=C["ink"], lw=1.6)
            rows.append(dict(policy=pol, device=dev, n=len(g), d_hit_med=g.d_hit_pt.median(), d_hit_min=g.d_hit_pt.min(),
                             d_hit_max=g.d_hit_pt.max(), ratio_mean_med=g.ratio_mean.median(), ratio_mean_min=g.ratio_mean.min(),
                             ratio_mean_max=g.ratio_mean.max(), better=int((g.ratio_mean < 0.98).sum()), worse=int((g.ratio_mean > 1.02).sum())))
    for a in (ax, ax2):
        a.set_xticks(range(len(pols))); a.set_xticklabels([SHORT[p] for p in pols], fontsize=7.2)
        a.axhline(0 if a is ax else 1, color=C["ink"], lw=0.9)
    ax.set_ylabel("hit-rate difference vs the matched LRU variant (percentage points)")
    ax.set_title("cache hits: does the learned score keep more?", loc="left", fontsize=9)
    ax2.set_ylabel("mean TTFT ÷ matched LRU variant (below 1 = proxy faster)")
    ax2.set_title("waiting time: does it help the user?", loc="left", fontsize=9)
    # device key via proxy artists
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=C["ink2"], alpha=0.35 + 0.3 * j, label=DEVICE_LABEL[dv]) for j, dv in enumerate(DEV_ORDER)]
    hs.append(Line2D([], [], color=C["ink"], lw=1.6, label="median over the device's 20 cells"))
    ax.legend(handles=hs, fontsize=7, loc="lower left")
    _frame(fig, "A CacheScout-style learned survival score behaves like recency on this trace; its gains come from the tiers, not the score",
           "Mechanism proxy of CacheScout (code unreleased; NOT CacheScout): online-learned gap distribution → survival × recency × size "
           "eviction score, optional local or cross-link lower tier, optional learned just-in-time prefetch. Each dot is one simulated cell "
           "(4 links × 5 tool-call regimes) at 40 edge sessions, cost model v2, seed 0, compared with the LRU-leaf variant that has the same "
           "tiers, so the difference isolates what the learned score and prefetch add. Three device classes, lighter to darker.", top=0.98)
    fig.savefig(out / f"fig14_cachescout_proxy_{tag}.png")
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="results/e2b")
    ap.add_argument("--out", default="experiments/E2-tier-sweep/figures")
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref, prox = load(pathlib.Path(a.rows))
    df = pair_rows(ref, prox)
    df.to_csv(out / f"cachescout_proxy_{a.tag}.csv", index=False)
    summ = fig14(df, out, a.tag)
    summ.to_csv(out / f"cachescout_proxy_summary_{a.tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} paired cells ({len(prox)} proxy rows); by sessions: {df.sessions.value_counts().to_dict()}")
    print(summ.round(3).to_string())
    # control gate: score alone in server_only vs LRU-leaf, all sessions
    so = df[(df.topology == "server_only") & (df.policy == "survival-score")]
    print(f"\ncontrol gate (server_only, survival-score vs LRU-leaf): n={len(so)} d_hit median {so.d_hit_pt.median():+.2f} pt "
          f"[{so.d_hit_pt.min():+.2f}, {so.d_hit_pt.max():+.2f}]; mean-TTFT ratio median {so.ratio_mean.median():.3f} "
          f"[{so.ratio_mean.min():.3f}, {so.ratio_mean.max():.3f}]")
    pf = df[df.policy.isin(["survival-score+local", "survival-score+local+learned-prefetch"])]
    piv = pf.pivot_table(index=KEY, columns="policy", values="ttft_mean")
    if piv.shape[1] == 2:
        same = np.isclose(piv.iloc[:, 0], piv.iloc[:, 1], rtol=1e-9).mean()
        print(f"learned prefetch changes mean TTFT in {100 * (1 - same):.1f}% of {len(piv)} local-spill cells")
    s120 = df[df.sessions == 120]
    if len(s120):
        print("\n120-session cells so far:")
        print(s120.groupby(["policy", "device"]).agg(n=("ratio_mean", "size"), d_hit_med=("d_hit_pt", "median"),
                                                       ratio_med=("ratio_mean", "median"), ratio_max=("ratio_mean", "max")).round(3).to_string())


if __name__ == "__main__":
    main()
