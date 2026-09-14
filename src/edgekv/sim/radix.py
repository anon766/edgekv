"""Block-granular radix prefix cache, extended to multiple tiers.

Seeded from third_party/agentic-kv-cache/src/replay.py (MIT). Keep its three
correctness properties -- they are easy to get wrong and it gets them right:

  * prefix-contiguous hits only: the longest resident prefix is usable, gaps break
    the chain
  * radix structure: a block with resident children is NOT evictable
  * the in-flight chain is pinned, or non-recency policies cannibalise themselves

TODO(dax, W2) — what we change:
  * capacity in BYTES per tier, not blocks globally
  * each node carries its current tier; `lp()` returns not just how much of the chain
    is resident but WHERE, because a prefix sitting on the far side of the link is a
    different thing from one in HBM
  * `insert` consults Policy.place() rather than a boolean evict()

Port the upstream tests along with the code; a subtly-broken radix invariant would
produce plausible-looking numbers that are wrong, which is the worst failure mode
available to us.
"""
raise NotImplementedError("W2 — dax: port from third_party/agentic-kv-cache/src/replay.py")
