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

    `availability` and `outage_mean_s` exist because no system in
    docs/02-sota-matrix.md handles link loss, which makes it a cheap place to find
    a real difference.
    """
    bandwidth_bps: float
    rtt_s: float
    availability: float = 1.0
    outage_mean_s: float | None = None
    measured: bool = False
    name: str = "unnamed"

    def transfer_time(self, nbytes: float) -> float:
        return self.rtt_s + nbytes / self.bandwidth_bps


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
    _by_name: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._by_name = {t.name: i for i, t in enumerate(self.tiers)}

    def index(self, tier_name: str) -> int:
        return self._by_name[tier_name]

    def crosses_link(self, src: str, dst: str) -> bool:
        return self.tiers[self.index(src)].side != self.tiers[self.index(dst)].side

    def move_time(self, nbytes: float, src: str, dst: str) -> float:
        """Wall-clock cost of relocating `nbytes` from tier `src` to tier `dst`.

        Charges the source read, the destination write, and the link crossing if the
        move changes host. This is THE function the hypothesis turns on: make it
        cheap and SOTA's offload-first instinct is right; make it expensive and
        recompute wins.
        """
        s, d = self.tiers[self.index(src)], self.tiers[self.index(dst)]
        t = s.read_time(nbytes) + d.write_time(nbytes)
        if s.side != d.side:
            if self.link is None:
                raise ValueError(f"{src}->{dst} crosses hosts but stack has no link")
            t += self.link.transfer_time(nbytes)
        return t

    @property
    def is_calibrated(self) -> bool:
        """False for stacks built from calibration/literature_defaults.yaml.

        Figures built from an uncalibrated stack get watermarked. See
        edgekv.analysis.watermark.
        """
        return "literature_defaults" not in self.calibration_file


# --- the three topologies (docs/01-system-model.md) --------------------------
# Built by edgekv.sim.cost.load_stack() from a calibration YAML; these names are the
# contract every experiment config refers to.
TOPOLOGIES = {
    "server_only": ["server_hbm", "server_dram", "server_nvme"],
    "edge_gpu":    ["edge_hbm", "edge_dram", "edge_nvme", "server_hbm", "server_dram"],
    "edge_cpu":    ["edge_dram", "edge_nvme", "server_hbm", "server_dram"],
}
