#!/usr/bin/env python3
"""Replay an E7 trace through an LRU prefix cache; compare with vLLM's cached_prefix_tokens."""
import json, os, sys, argparse
from collections import OrderedDict, Counter

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--block", type=int, default=None, help="tokens per block (default: from trace.meta.json)")
ap.add_argument("--capacity-blocks", type=int, default=0, help="cache size in blocks, 0 = unlimited")
a = ap.parse_args()

blk = a.block
meta = a.trace.replace("trace.json", "trace.meta.json")
if blk is None and os.path.exists(meta):
    blk = json.load(open(meta)).get("tok_per_block")
if not blk:
    sys.exit("block size not found: pass --block")

calls = [r for s in json.load(open(a.trace)) for r in s["requests"]]
calls.sort(key=lambda r: r["global_call"])          # order vLLM served them

cache, rows = OrderedDict(), []
for r in calls:
    hs = r["block_hashes"]
    n = 0
    for h in hs:                                     # hashes are prefix-chained
        if h not in cache: break
        n += 1
    for h in hs:
        cache[h] = True; cache.move_to_end(h)
    while a.capacity_blocks and len(cache) > a.capacity_blocks:
        cache.popitem(last=False)
    vl = r.get("cached_prefix_tokens") or 0
    rows.append((r["global_call"], r["session_id"], n * blk, vl, vl // blk * blk, r["input_tokens"]))

tin = sum(x[5] for x in rows)
sim, vl, vf = (sum(x[i] for x in rows) for i in (2, 3, 4))
print(f"calls {len(rows)}   block {blk} tok   capacity {a.capacity_blocks or 'unlimited'}")
print(f"input tokens            {tin:>12,}")
print(f"vLLM cached             {vl:>12,}  {vl/tin:6.1%}")
print(f"vLLM, whole blocks      {vf:>12,}  {vf/tin:6.1%}")
print(f"simulator hits          {sim:>12,}  {sim/tin:6.1%}")
print("per call: simulator - vLLM (whole blocks)")
for k, c in sorted(Counter((x[2] - x[4]) // blk for x in rows).items()):
    print(f"  {k:+3d} blocks: {c}")
print("largest differences (global_call, session, sim, vLLM):")
for x in sorted(rows, key=lambda x: abs(x[2] - x[4]), reverse=True)[:10]:
    print(" ", x[0], x[1], x[2], x[3])
