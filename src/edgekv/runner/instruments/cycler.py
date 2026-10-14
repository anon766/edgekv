"""A multi-channel battery cycler emulated from recorded cells.

Interface vocabulary follows UniLabOS's Neware battery-test-system driver (720 channels,
plate model; actions submit/start a test, query a channel/plate status, export status) so
the runner's device layer has a real UniLabOS counterpart. The code is original; nothing is
copied from `third_party/Uni-Lab-OS/unilabos/devices/` (proprietary licence).

What is recorded vs. assumed, per cycle event: durations and all measurements are RECORDED
(the chosen cell's data); the mapping "protocol requested -> which recorded cell plays it" is
the static-replay limit: a protocol can only be served by cells that were actually cycled
under it. When the campaign asks for a protocol with no untaken cell, the nearest tested
protocol (by C-rate vector) is substituted and the substitution is logged on the event.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import re
from dataclasses import dataclass, field

from edgekv.runner.clock import CampaignClock
from edgekv.runner.datasets.battery import CellRecord, protocol_table
from edgekv.runner.instruments.stream import CycleEvent, CycleStream

_CRATE = re.compile(r"(\d+(?:\.\d+)?)C")


def protocol_vector(policy: str) -> list[float]:
    """'3.6C(80%)-3.6C' -> [3.6, 3.6]; '5.4C(40%)-3.6C' -> [5.4, 3.6]; multi-step strings
    such as '7.0C-4.8C-5.2C-3.45C' -> [7.0, 4.8, 5.2, 3.45]."""
    return [float(x) for x in _CRATE.findall(policy)]


def protocol_distance(a: str, b: str) -> float:
    va, vb = protocol_vector(a), protocol_vector(b)
    if not va or not vb:
        return float("inf")
    n = max(len(va), len(vb))
    va = va + [va[-1]] * (n - len(va))
    vb = vb + [vb[-1]] * (n - len(vb))
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))


@dataclass
class ChannelState:
    channel: int
    cell_id: str | None = None
    protocol: str | None = None
    requested_protocol: str | None = None
    substituted: bool = False
    stream: CycleStream | None = None
    status: str = "idle"          # idle | running | stopped | finished | flagged
    stop_reason: str | None = None
    cycles_done: int = 0
    started_phys_s: float | None = None


@dataclass
class ArbinCycler:
    """`n_channels` channels sharing one data-acquisition host (the asyncio.Lock), replaying
    recorded cells. `max_cycles` caps each channel's run (Attia: 100 cycles then terminate)."""
    cells: dict[str, CellRecord]
    clock: CampaignClock
    n_channels: int = 48
    max_cycles: int = 100
    daq_hold_phys_s: float = 20.0     # per-cycle acquisition/transfer hold on the shared host (assumption, labelled)
    seed: int = 0
    device_id: str = "cycler_1"
    split_charge: bool = False        # cadence=step: a second observation after the charge step
    channels: dict[int, ChannelState] = field(init=False)
    _taken: set[str] = field(init=False, default_factory=set)
    _daq: asyncio.Lock = field(init=False, default_factory=asyncio.Lock)
    _rng: random.Random = field(init=False)
    log: list[dict] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.channels = {ch: ChannelState(ch) for ch in range(self.n_channels)}
        self._rng = random.Random(self.seed)
        self._by_protocol = protocol_table(self.cells)

    # ---- UniLabOS-shaped actions ---------------------------------------------------
    def protocols(self) -> list[str]:
        return sorted(self._by_protocol)

    def available_cells(self, protocol: str) -> list[str]:
        return [c for c in self._by_protocol.get(protocol, []) if c not in self._taken]

    def start_protocol(self, channel: int, protocol: str) -> dict:
        """Assign a recorded cell under `protocol` to `channel` and start streaming its cycles.
        Returns the action result dict (UniLabOS return_info style)."""
        st = self.channels[channel]
        if st.status == "running":
            return {"suc": False, "error": f"channel {channel} busy", "return_value": None}
        requested = protocol
        avail = self.available_cells(protocol)
        substituted = False
        if not avail:
            # nearest tested protocol with a free cell
            cands = [(protocol_distance(protocol, p), p) for p in self._by_protocol if self.available_cells(p)]
            if not cands:
                return {"suc": False, "error": "no recorded cells left", "return_value": None}
            cands.sort()
            protocol = cands[0][1]
            avail = self.available_cells(protocol)
            substituted = True
        cell_id = self._rng.choice(avail)
        self._taken.add(cell_id)
        cell = self.cells[cell_id]
        last = min(self.max_cycles, cell.n_cycles) - 1
        st.cell_id, st.protocol, st.requested_protocol, st.substituted = cell_id, protocol, requested, substituted
        st.stream = CycleStream(cell, self.clock, channel, 0, last, split_charge=self.split_charge)
        st.status, st.stop_reason, st.cycles_done = "running", None, 0
        st.started_phys_s = self.clock.phys()
        self.log.append({"action": "start_protocol", "channel": channel, "requested": requested,
                         "served": protocol, "cell": cell_id, "substituted": substituted,
                         "phys_s": st.started_phys_s})
        return {"suc": True, "error": None, "return_value": {"channel": channel, "protocol": protocol,
                "requested_protocol": requested, "substituted": substituted, "cell": cell_id,
                "max_cycles": last + 1}}

    async def read_cycle(self, channel: int) -> CycleEvent | None:
        """Block until the channel's next cycle completes (recorded duration, compressed)."""
        st = self.channels[channel]
        if st.status != "running" or st.stream is None:
            return None
        ev = await st.stream.next_cycle(self._daq, self.daq_hold_phys_s)
        if ev is None:
            st.status = "finished"
            return None
        if ev.phase == "cycle":
            st.cycles_done += 1
            if st.stream.remaining() == 0:
                st.status = "finished"
        return ev

    def stop(self, channel: int, reason: str, flagged: bool = False) -> dict:
        st = self.channels[channel]
        st.status = "flagged" if flagged else "stopped"
        st.stop_reason = reason
        self.log.append({"action": "flag_channel" if flagged else "stop_channel", "channel": channel,
                         "reason": reason, "cycles_done": st.cycles_done, "phys_s": self.clock.phys()})
        return {"suc": True, "error": None, "return_value": {"channel": channel, "status": st.status}}

    def get_channel_status(self, channel: int) -> dict:
        st = self.channels[channel]
        return {"channel": channel, "status": st.status, "cell": st.cell_id, "protocol": st.protocol,
                "cycles_done": st.cycles_done, "stop_reason": st.stop_reason}

    def export_status_json(self) -> str:
        return json.dumps([self.get_channel_status(ch) for ch in range(self.n_channels)])

    def free_channels(self) -> list[int]:
        return [ch for ch, st in self.channels.items() if st.status in ("idle", "stopped", "finished", "flagged")]
