"""Multi-tier memory hierarchy with an explicit edge<->server link.

This is the project's contribution to the simulator. Upstream
(third_party/agentic-kv-cache) models a SINGLE flat cache whose capacity is counted
in blocks and where eviction is free. That is exactly the server-only assumption
docs/00-hypothesis.md calls A1/A3: one pool, uniform access cost, free offload.

Here a block's cost to reach depends on WHERE IT LIVES, and three actions compete
for every block:

    keep    - stay resident in a fast tier          (pay capacity)
    demote  - move down, or across the link         (pay bandwidth now, less later)
    drop    - evict entirely and recompute on use   (pay prefill)

In `server_only`, demote is nearly free, which is why SOTA offloads aggressively.
In `edge_*` with a slow link and hour-long tool stalls, drop can beat demote. That
inversion is the mechanism H1 predicts. Everything in this module exists to make it
measurable.
"""
from __future__ import annotations

import bisect

from dataclasses import dataclass, field

Side = str  # "edge" | "server"


@dataclass(frozen=True)
class Tier:
    """One level of the hierarchy.

    Capacity is in BYTES, not blocks. Upstream counts blocks, which silently
    assumes every block costs the same to hold -- false the moment tiers differ and
    false across models with different KV geometry.
    """
    name: str
    side: Side
    capacity_bytes: float
    read_bw: float          # bytes/s
    write_bw: float         # bytes/s
    latency_s: float = 0.0

    def read_time(self, nbytes: float) -> float:
        return self.latency_s + nbytes / self.read_bw

    def write_time(self, nbytes: float) -> float:
        return self.latency_s + nbytes / self.write_bw


@dataclass
class Link:
    """The edge<->server link. A first-class costed resource, not a free pipe.

    UNITS. `bandwidth_bps` and `bandwidth_up_bps` are BITS per second, as iperf3 and
    calibration/link_profiles.yaml report them. `transfer_time()` takes BYTES. The
    E2 grid committed on 2026-09-30 divided bytes by bits/s, making every link
    transfer 8x too cheap; `legacy_units=True` reproduces that arithmetic so the old
    rows can be regenerated exactly, and nothing else should ever set it.

    DIRECTION. A KV fetch (server -> edge, "down") and a KV offload (edge -> server,
    "up") run on different bandwidths on the measured links (74.7 vs 121.2 Mb/s on
    Phoenix). `bandwidth_up_bps` falls back to `bandwidth_bps` when a profile has
    only one figure.

    `availability` and `outage_mean_s` exist because no system in
    docs/02-sota-matrix.md handles link loss, which makes it a cheap place to find
    a real difference. They are loaded but not yet modelled.
    """
    bandwidth_bps: float
    rtt_s: float
    availability: float = 1.0
    outage_mean_s: float | None = None
    measured: bool = False
    name: str = "unnamed"
    bandwidth_up_bps: float | None = None
    legacy_units: bool = False

    def bw_bytes_per_s(self, direction: str = "down") -> float:
        bits = self.bandwidth_bps if direction == "down" else (
            self.bandwidth_up_bps or self.bandwidth_bps)
        if self.legacy_units:
            return bits          # the 2026-09-30 arithmetic: bits/s read as bytes/s
        return bits / 8.0

    def serialisation_time(self, nbytes: float, direction: str = "down") -> float:
        """Time the link is BUSY carrying nbytes, excluding RTT."""
        return nbytes / self.bw_bytes_per_s(direction)

    def transfer_time(self, nbytes: float, direction: str = "down") -> float:
        """Unloaded latency of one transfer: one RTT plus serialisation."""
        return self.rtt_s + self.serialisation_time(nbytes, direction)


class LinkQueue:
    """The link as a SHARED resource: one FIFO per direction.

    Without this, every transfer is priced as if it had the link to itself. The
    committed E2 grid shipped 6.7-11 TB per run across a 75 Mb/s link whose capacity
    over the ~52 h simulated span is ~1.7 TB -- physically impossible, and invisible
    because nothing tracked when the link was busy. A transfer issued at `t` now
    starts at max(t, when the link frees up, when the data is available) and holds
    the link for its serialisation time. RTT is paid once per transfer, not per block.
    """

    def __init__(self, link: Link):
        self.link = link
        self.free_at = {"up": 0.0, "down": 0.0}
        self.busy_s = {"up": 0.0, "down": 0.0}
        self.bytes = {"up": 0.0, "down": 0.0}
        self.max_backlog_s = {"up": 0.0, "down": 0.0}
        # Busy-time ledgers so a transfer's wait can be attributed to WHOSE earlier transfers
        # were ahead of it (2026-10-15: "is a lone session queueing behind itself?"): one
        # global ledger per direction and one per owning session. A ledger is the sorted
        # segment starts/ends with a prefix sum of busy time, so "busy time at or after t"
        # is one bisect. The first version kept a deque of segments and scanned the ones
        # not yet finished at every reserve; with a backlog of hours nothing is ever
        # finished, the scan is O(transfers) per transfer, and the T2a attribution jobs
        # (14074350, 14231457) never completed a single cell (2026-10-20).
        self._ledger = {"up": _BusyLedger(), "down": _BusyLedger()}
        self._owner_ledger = {"up": {}, "down": {}}
        # Attribution of the most recent reserve(): seconds of its wait spent behind the
        # same owner's transfers, behind other owners' transfers, and waiting for its own
        # data to land (`not_before`, i.e. an upload that had not finished). Exact when the
        # owner is one session (the fetch path, which is what the engine records); for a
        # set owner (a shared block's write-back) the self share is the members' sum,
        # capped at the total.
        self.last_wait_self = 0.0
        self.last_wait_other = 0.0
        self.last_wait_avail = 0.0

    def backlog(self, direction: str, t: float) -> float:
        return max(0.0, self.free_at[direction] - t)

    def reserve(self, nbytes: float, direction: str, t: float,
                not_before: float = 0.0, owner=None) -> tuple[float, float]:
        """Queue a transfer. Returns (start, end) in wall-clock seconds, where `end`
        includes one RTT. Advances the per-direction free time. `owner` (a session id,
        or a set of them) is used only to attribute the wait; see last_wait_*."""
        free = self.free_at[direction]
        start = max(t, not_before, free)
        # wait behind traffic already on the link: busy time in [t, free). Every recorded
        # segment ends by `free`, so that is the ledger's busy time at or after t.
        self_s = other_s = 0.0
        if free > t:
            total = self._ledger[direction].busy_after(t)
            owners = self._owner_ledger[direction]
            members = () if owner is None else (tuple(owner) if isinstance(owner, (set, frozenset)) else (owner,))
            self_s = min(total, sum(owners[m].busy_after(t) for m in members if m in owners))
            other_s = max(0.0, total - self_s)
        self.last_wait_self, self.last_wait_other = self_s, other_s
        self.last_wait_avail = max(0.0, not_before - max(t, free))
        ser = self.link.serialisation_time(nbytes, direction)
        self.free_at[direction] = start + ser
        self.busy_s[direction] += ser
        self.bytes[direction] += nbytes
        self.max_backlog_s[direction] = max(self.max_backlog_s[direction],
                                            self.free_at[direction] - t)
        self._ledger[direction].add(start, start + ser)
        if owner is not None:
            for m in (tuple(owner) if isinstance(owner, (set, frozenset)) else (owner,)):
                self._owner_ledger[direction].setdefault(m, _BusyLedger()).add(start, start + ser)
        return start, start + ser + self.link.rtt_s


class _BusyLedger:
    """Non-overlapping busy segments in start order with a prefix sum of their durations.
    `busy_after(t)` = busy time at or after t, in one bisect: whole segments starting at or
    after t plus the tail of the one that straddles t."""

    __slots__ = ("starts", "ends", "cum")

    def __init__(self):
        self.starts, self.ends, self.cum = [], [], [0.0]

    def add(self, start: float, end: float) -> None:
        self.starts.append(start)
        self.ends.append(end)
        self.cum.append(self.cum[-1] + (end - start))

    def busy_after(self, t: float) -> float:
        i = bisect.bisect_right(self.starts, t)
        tot = self.cum[-1] - self.cum[i]
        if i > 0 and self.ends[i - 1] > t:
            tot += self.ends[i - 1] - t
        return tot


def _same_owner(a, b) -> bool:
    """Owners are session ids or sets of them (a shared block)."""
    if a is None or b is None:
        return False
    sa = a if isinstance(a, (set, frozenset)) else {a}
    sb = b if isinstance(b, (set, frozenset)) else {b}
    return not sa.isdisjoint(sb)


@dataclass
class TierStack:
    """An ordered hierarchy plus the link that splits it.

    Ordered fastest-first. `tiers[i].side` tells you which host it is on; crossing
    from an edge tier to a server tier pays `link`.
    """
    name: str
    tiers: list[Tier]
    link: Link | None = None
    calibration_file: str = ""
    calibration_sha: str = ""
    # Measured END-TO-END cost of a specific tier pair, keyed (src, dst). Preferred
    # over summing the two tiers' own rates -- see move_time().
    path_bw: dict[tuple[str, str], float] = field(default_factory=dict)
    # Tiers whose constants came from literature_defaults rather than measurement.
    # Non-empty => every figure from this stack is UNCALIBRATED.
    uncalibrated_tiers: list[str] = field(default_factory=list)
    # "fifo": the link is a shared per-direction queue (LinkQueue). "unconstrained":
    # every transfer is priced in isolation, as the 2026-09-30 grid did.
    link_model: str = "fifo"
    # v3: tier name -> callable(t) giving bytes of that tier occupied by things that are
    # not KV (instrument buffers, feature stores, analysis, serving non-KV memory).
    # Empty => every tier is all-KV, as in v2. See analysis/footprint.py.
    reserved: dict[str, object] = field(default_factory=dict, repr=False)
    _by_name: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    queue: LinkQueue | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._by_name = {t.name: i for i, t in enumerate(self.tiers)}
        if self.link_model not in ("fifo", "unconstrained"):
            raise ValueError(f"link_model must be fifo|unconstrained, got {self.link_model!r}")
        self.queue = LinkQueue(self.link) if self.link is not None else None

    def index(self, tier_name: str) -> int:
        return self._by_name[tier_name]

    def crosses_link(self, src: str, dst: str) -> bool:
        return self.tiers[self.index(src)].side != self.tiers[self.index(dst)].side

    def direction(self, src: str, dst: str) -> str:
        """"up" = edge -> server (an offload), "down" = server -> edge (a fetch)."""
        return "up" if self.tiers[self.index(dst)].side == "server" else "down"

    def local_move_time(self, nbytes: float, src: str, dst: str) -> float:
        """The host-side part of a move: source read + destination write, or the
        measured end-to-end path rate when one exists. No link."""
        s, d = self.tiers[self.index(src)], self.tiers[self.index(dst)]
        pb = self.path_bw.get((src, dst)) or self.path_bw.get((dst, src))
        if pb is not None:
            return max(s.latency_s, d.latency_s) + nbytes / pb
        return s.read_time(nbytes) + d.write_time(nbytes)

    def move_time(self, nbytes: float, src: str, dst: str) -> float:
        """UNLOADED wall-clock cost of relocating `nbytes` from tier `src` to `dst`:
        what the transfer would cost if the link were idle. Stateless -- policies use
        it to estimate; the engine uses `move()` to actually charge.

        Charges the source read, the destination write, and the link crossing if the
        move changes host. This is THE function the hypothesis turns on: make it
        cheap and SOTA's offload-first instinct is right; make it expensive and
        recompute wins.
        """
        s, d = self.tiers[self.index(src)], self.tiers[self.index(dst)]

        # A measured path rate beats summing two tier rates. E1's HBM<->DRAM figure
        # (27.0 GB/s pinned) is the END-TO-END PCIe cost, already including both the
        # device read and the host write. Adding the tiers' own rates on top would
        # double-count the very thing that was measured.
        pb = self.path_bw.get((src, dst)) or self.path_bw.get((dst, src))
        if pb is not None:
            t = max(s.latency_s, d.latency_s) + nbytes / pb
        else:
            t = s.read_time(nbytes) + d.write_time(nbytes)

        if s.side != d.side:
            if self.link is None:
                raise ValueError(f"{src}->{dst} crosses hosts but stack has no link")
            t += self.link.transfer_time(nbytes, self.direction(src, dst))
        return t

    def move(self, nbytes: float, src: str, dst: str, t: float,
             not_before: float = 0.0, owner=None) -> tuple[float, float]:
        """Actually perform a move at wall-clock `t`. Returns (latency, completion).

        `latency` is what the mover waits (completion - t); `completion` is when the
        bytes are usable at `dst`. Under `link_model="fifo"` a cross-host move waits
        for the link to free up and for `not_before` (e.g. the moment the data finished
        arriving at `src` from an earlier move). Under "unconstrained" it is just
        `move_time()` -- the old arithmetic.
        """
        if not self.crosses_link(src, dst) or self.link_model == "unconstrained":
            dt = self.move_time(nbytes, src, dst)
            return dt, t + dt
        if self.link is None:
            raise ValueError(f"{src}->{dst} crosses hosts but stack has no link")
        local = self.local_move_time(nbytes, src, dst)
        _start, end = self.queue.reserve(nbytes, self.direction(src, dst), t, not_before, owner=owner)
        end += local
        return end - t, end

    def last_wait_split(self) -> tuple[float, float, float]:
        """(self, other, avail) attribution of the most recent link-crossing move's wait;
        zeros if the stack has no link."""
        q = self.queue
        return (q.last_wait_self, q.last_wait_other, q.last_wait_avail) if q is not None else (0.0, 0.0, 0.0)

    def link_backlog(self, direction: str, t: float) -> float:
        """Seconds of already-queued traffic ahead of a transfer issued now."""
        if self.queue is None or self.link_model != "fifo":
            return 0.0
        return self.queue.backlog(direction, t)

    @property
    def is_calibrated(self) -> bool:
        """False if ANY tier's constants came from literature_defaults.

        A stack is only as calibrated as its least-measured tier, so one placeholder
        makes the whole result UNCALIBRATED. `uncalibrated_tiers` names which.
        """
        return (not self.uncalibrated_tiers
                and "literature_defaults" not in self.calibration_file)

    def describe(self) -> str:
        """One-line provenance, for embedding in results."""
        cal = "calibrated" if self.is_calibrated else (
            "UNCALIBRATED: " + ",".join(self.uncalibrated_tiers or ["literature_defaults"]))
        link = f", link={self.link.name}" if self.link else ""
        return f"{self.name} [{self.calibration_file} @ {self.calibration_sha}{link}] {cal}"


# --- the three topologies (docs/01-system-model.md) --------------------------
# Built by edgekv.sim.cost.load_stack() from a calibration YAML; these names are the
# contract every experiment config refers to.
TOPOLOGIES = {
    "server_only": ["server_hbm", "server_dram", "server_nvme"],
    "edge_gpu":    ["edge_hbm", "edge_dram", "edge_nvme", "server_hbm", "server_dram"],
    "edge_cpu":    ["edge_dram", "edge_nvme", "server_hbm", "server_dram"],
}
