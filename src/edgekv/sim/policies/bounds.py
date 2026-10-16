"""The two bounds every retention policy sits between (T4, 2026-10-16).

Both are LRU-leaf with a capacity the sweep sets, not new eviction logic. They exist as
distinct classes only so rows record a distinct `policy` name and resume can tell them
from the real LRU-leaf cell.

  NoCache      fast tier of zero bytes: every request takes the Engine's infeasible path
               (full prefill, nothing retained, counted in `blocked`). The throughput floor.
  InfiniteLRU  fast tier of 1e18 bytes: nothing is ever evicted, every repeat prefix hits.
               The ceiling a perfect retention policy with unbounded memory would reach;
               TTFT is then the measured context term plus the prefill of genuinely new
               tokens.
"""
from __future__ import annotations

from .lru_leaf import LRULeafDrop

INFINITE_BYTES = 1e18


class NoCache(LRULeafDrop):
    name = "no-cache"


class InfiniteLRU(LRULeafDrop):
    name = "LRU-leaf-infinite"
