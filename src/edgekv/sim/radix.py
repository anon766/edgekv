"""Block-granular radix prefix cache, extended to multiple tiers.

Ported from third_party/agentic-kv-cache/src/replay.py (MIT). Its three correctness
properties are preserved exactly, because they are easy to get wrong and it gets them
right:

  * prefix-contiguous hits -- the longest resident prefix is usable; a gap breaks the
    chain, and the rest must be recomputed even if it is physically present
  * radix structure -- a block with resident children is NOT evictable, because
    removing it would break every descendant chain
  * the in-flight chain is pinned -- otherwise a non-recency policy cannibalises the
    request it is currently serving

WHAT WE ADD (docs/00-hypothesis.md, assumptions A1 and A3):

  * capacity in BYTES PER TIER, not blocks globally. Upstream counts blocks, which
    assumes every block costs the same to hold -- false the moment tiers differ, and
    false across models whose KV geometry differs by 2.3x (see F-2).
  * every node records WHICH TIER it is in. Residency alone is no longer the state;
    location is, because location determines cost.
  * eviction becomes placement: the policy returns a Decision (keep / demote to a
    named tier / drop) rather than a boolean.

DEMOTION AND THE RADIX INVARIANT -- THE PER-TIER RULE. Only leaves may be demoted or
dropped, as upstream. But "leaf" has to be read PER TIER: a block is a leaf if it has
no resident children *in its own tier*.

Found by a failing test, and it is not a detail. With a global definition, demoting a
leaf leaves it resident, so its parent still has a resident child and never becomes a
leaf -- meaning a linear chain can only ever give up ONE block to demotion, after which
the tier is stuck and the insert is `blocked`. Observed directly: a 3-block chain in a
3-block tier freed exactly one block and then wedged.

The per-tier reading is also the physically correct one. The constraint that makes an
interior block unevictable is that its descendants' chain must stay contiguous in the
memory being attended from. If a child has moved to DRAM, it is no longer part of the
HBM chain, and the parent genuinely is an HBM leaf. Contiguity is a property of a tier,
not of the cache as a whole.
"""
from __future__ import annotations

import collections


class Node:
    __slots__ = ("bid", "parent", "kids", "last", "hits", "sess", "depth", "ins", "tier")

    def __init__(self, bid, parent, depth, t, tier):
        self.bid = bid
        self.parent = parent
        # Resident children, by block id. Stored explicitly rather than as a count
        # because leaf-ness is now per-tier and needs each child's tier -- see the
        # module docstring.
        self.kids: set = set()
        self.last = t
        self.hits = 0
        self.sess = set()
        self.depth = depth
        self.ins = t
        self.tier = tier

    @property
    def nkids(self) -> int:
        """Total resident children, any tier. Structural integrity only."""
        return len(self.kids)


class TieredCache:
    """A radix prefix cache spread over an ordered TierStack.

    New blocks are admitted to tier 0 (the fastest). When a tier is over its byte
    capacity the policy is asked what to do with a victim leaf; cascading demotions
    are handled by re-checking the destination tier.
    """

    def __init__(self, stack, policy, tok_per_block: int, kv_bytes_per_token: int,
                 max_cascade: int = 64):
        self.stack = stack
        self.policy = policy
        self.tpb = tok_per_block
        self.block_bytes = tok_per_block * kv_bytes_per_token
        self.max_cascade = max_cascade

        # Replay step index, set by the engine each request. Wall-clock `t` is what
        # policies see in their hooks, but an OFFLINE oracle needs position in the
        # event list -- "furthest next use" is a statement about order, not seconds.
        self.step = 0

        self.node: dict[int, Node] = {}
        self.pinned: set[int] = set()
        self.bytes_in: dict[str, float] = {t.name: 0.0 for t in stack.tiers}
        self.tier_names = [t.name for t in stack.tiers]
        self.cap = {t.name: t.capacity_bytes for t in stack.tiers}

        self.hist_hits: collections.Counter = collections.Counter()
        # accounting
        self.evictions = 0
        self.demotions = 0
        self.promotions = 0
        self.blocked = 0          # could not free space at all
        self.bytes_moved: dict[tuple[str, str], float] = collections.defaultdict(float)
        self.move_seconds = 0.0
        self.link_bytes = 0.0

    # --- structure ------------------------------------------------------
    def is_leaf(self, b) -> bool:
        """No resident child IN THE SAME TIER, and not pinned. See the module docstring
        for why this is per-tier rather than global."""
        nd = self.node.get(b)
        if nd is None or b in self.pinned:
            return False
        for kid in nd.kids:
            knd = self.node.get(kid)
            if knd is not None and knd.tier == nd.tier:
                return False
        return True

    def lp(self, chain) -> int:
        """Length of the longest resident prefix, in blocks. Tier-agnostic:
        a block counts as resident wherever it lives."""
        k = 0
        for b in chain:
            if b in self.node:
                k += 1
            else:
                break
        return k

    def prefix_tiers(self, chain, upto: int) -> collections.Counter:
        """How the resident prefix is distributed across tiers.

        The engine needs this to price a hit: a block already in tier 0 is free to
        use, one sitting across the link is not.
        """
        c: collections.Counter = collections.Counter()
        for i in range(upto):
            nd = self.node.get(chain[i])
            if nd is not None:
                c[nd.tier] += 1
        return c

    def touch(self, chain, upto: int, t: float) -> None:
        # Only the deepest hit block can be a leaf (interior nodes have resident
        # children and are unevictable), so updating just that block is exact for
        # every leaf-based policy -- and O(1) instead of O(len).
        if upto == 0:
            return
        b = chain[upto - 1]
        nd = self.node[b]
        nd.last = t
        nd.hits += 1
        self.policy.on_touch(self, b, t)

    # --- movement -------------------------------------------------------
    def _account_move(self, src: str, dst: str, nbytes: float) -> float:
        dt = self.stack.move_time(nbytes, src, dst)
        self.bytes_moved[(src, dst)] += nbytes
        self.move_seconds += dt
        if self.stack.crosses_link(src, dst):
            self.link_bytes += nbytes
        return dt

    def promote(self, b, dst: str, t: float) -> float:
        """Move a block to a faster tier so it can be used. Returns seconds."""
        nd = self.node[b]
        if nd.tier == dst:
            return 0.0
        src = nd.tier
        dt = self._account_move(src, dst, self.block_bytes)
        self.bytes_in[src] -= self.block_bytes
        self.bytes_in[dst] += self.block_bytes
        nd.tier = dst
        self.promotions += 1
        self._notify_tier_change(nd, src, dst)
        self._make_room(dst, t)
        return dt

    def demote(self, b, dst: str, t: float) -> float:
        nd = self.node[b]
        src = nd.tier
        if self.tier_names.index(dst) <= self.tier_names.index(src):
            raise ValueError(f"demote must move down: {src} -> {dst}")
        dt = self._account_move(src, dst, self.block_bytes)
        self.bytes_in[src] -= self.block_bytes
        self.bytes_in[dst] += self.block_bytes
        nd.tier = dst
        self.demotions += 1
        self._notify_tier_change(nd, src, dst)
        return dt

    def _notify_tier_change(self, nd, src: str, dst: str) -> None:
        """A tier change can make the parent a leaf (child left the parent's tier) or
        stop it being one (child arrived in it). Both must reach the policy, or its
        heap never learns about candidates created by movement rather than eviction."""
        pnd = self.node.get(nd.parent) if nd.parent is not None else None
        if pnd is not None and pnd.tier in (src, dst) and self.is_leaf(nd.parent):
            self.policy.on_becomes_leaf(self, nd.parent)
        # nd itself may have become a leaf in its new tier
        if self.is_leaf(nd.bid):
            self.policy.on_becomes_leaf(self, nd.bid)

    def drop(self, b) -> bool:
        nd = self.node.pop(b, None)
        if nd is None:
            return False
        self.hist_hits[b] = nd.hits
        self.bytes_in[nd.tier] -= self.block_bytes
        if nd.parent is not None:
            pnd = self.node.get(nd.parent)
            if pnd is not None:
                pnd.kids.discard(b)
                if self.is_leaf(nd.parent):
                    self.policy.on_becomes_leaf(self, nd.parent)
        self.policy.on_drop(self, b, nd)
        self.evictions += 1
        return True

    # --- admission ------------------------------------------------------
    def _add(self, b, parent, depth: int, t: float, tier: str) -> None:
        nd = Node(b, parent, depth, t, tier)
        nd.hits = self.hist_hits.get(b, 0)
        self.node[b] = nd
        self.bytes_in[tier] += self.block_bytes
        if parent is not None:
            pnd = self.node.get(parent)
            if pnd is not None:
                pnd.kids.add(b)
        self.policy.on_insert(self, b, t)

    def _make_room(self, tier: str, t: float, need: float = 0.0) -> bool:
        """Free space in `tier` until `need` more bytes would still fit.

        `need` matters for exactness against upstream, which evicts while
        `n + 1 > cap` -- i.e. it guarantees room for the block about to be added,
        rather than merely that the tier is within capacity right now. Checking after
        the fact lets a tier hold one block too many, which showed up as 236 extra
        evictions in 5.16M on the bridge test. Small, but the bridge has to be exact
        or it is not a bridge.
        """
        for _ in range(self.max_cascade):
            if self.bytes_in[tier] + need <= self.cap[tier]:
                return True
            victim = self.policy.select_victim(self, tier, t)
            if victim is None:
                return False
            d = self.policy.place(self, victim, t, self.stack)
            if d.action == "drop":
                if not self.drop(victim):
                    return False
            elif d.action == "demote":
                dst = d.tier
                if dst is None or self.tier_names.index(dst) <= self.tier_names.index(tier):
                    raise ValueError(f"demote target {dst!r} is not below {tier!r}")
                self.demote(victim, dst, t)
                # The destination may now be over capacity: recurse before continuing,
                # or a chain of demotions silently overfills the bottom tier.
                if not self._make_room(dst, t):
                    return False
            else:  # "keep" on a tier that is over capacity would loop forever
                return False
        return self.bytes_in[tier] + need <= self.cap[tier]

    def insert(self, chain, start: int, t: float, sess) -> None:
        """Admit chain[start:] into the fastest tier, pinning the whole chain."""
        self.pinned = set(chain)
        try:
            for i in range(start, len(chain)):
                if not self._make_room(self.tier_names[0], t, need=self.block_bytes):
                    self.blocked += 1
                    return
                self._add(chain[i], chain[i - 1] if i else None, i, t, self.tier_names[0])
        finally:
            self.pinned = set()
        for b in chain:
            nd = self.node.get(b)
            if nd is not None:
                nd.sess.add(sess)

    # --- reporting ------------------------------------------------------
    def occupancy(self) -> dict[str, float]:
        return {name: self.bytes_in[name] / self.cap[name] if self.cap[name] else 0.0
                for name in self.tier_names}

    def blocks_per_tier(self) -> collections.Counter:
        c: collections.Counter = collections.Counter()
        for nd in self.node.values():
            c[nd.tier] += 1
        return c
