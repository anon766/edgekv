"""A recorded cell replayed as a live channel: cycles arrive at their recorded durations,
compressed by the campaign clock. This is simulation/replay, labelled as such.

Recorded: per-cycle duration (t[-1] of the within-cycle log), charge time, all summaries.
Assumed: cycles are back to back (the protocol cycles continuously; rests of 1 s-5 min are
inside the recorded cycle time). Not available: absolute wall timestamps per cycle.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from edgekv.runner.clock import CampaignClock
from edgekv.runner.datasets.battery import CellRecord, CycleRecord


@dataclass
class CycleEvent:
    channel: int
    cell_id: str
    cycle_idx: int               # 0-based into the cell's cycles
    record: CycleRecord
    phys_start_s: float
    phys_end_s: float
    wall_start: float
    wall_end: float
    daq_wait_wall_s: float = 0.0  # time spent waiting for the shared acquisition host
    phase: str = "cycle"          # "cycle" (after discharge) or "charge" (after the fast-charge step; cadence=step)


@dataclass
class CycleStream:
    cell: CellRecord
    clock: CampaignClock
    channel: int
    start_cycle_idx: int = 0
    stop_after_idx: int | None = None    # last cycle index to emit (inclusive)
    split_charge: bool = False           # cadence=step: emit a "charge" event at the end of the charge step too
    _idx: int = field(init=False)
    _phys_cursor: float = field(init=False)
    _charge_done: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._idx = self.start_cycle_idx
        self._phys_cursor = self.clock.phys()

    def remaining(self) -> int:
        last = len(self.cell.cycles) - 1 if self.stop_after_idx is None else min(self.stop_after_idx, len(self.cell.cycles) - 1)
        return max(0, last - self._idx + 1)

    async def next_cycle(self, daq_lock: asyncio.Lock | None = None, daq_hold_phys_s: float = 0.0) -> CycleEvent | None:
        """Wait the recorded cycle duration (compressed), then, if a shared acquisition host is
        modelled, hold it for `daq_hold_phys_s` (compressed) -- 48 channels finishing together
        contend for it, which is the labgen Device pattern with recorded instead of sampled time."""
        if self.remaining() <= 0:
            return None
        rec = self.cell.cycles[self._idx]
        phys_start = self._phys_cursor
        wall_start = self.clock.wall()
        charge_s = rec.charge_time_min * 60.0 if (self.split_charge and rec.charge_time_min == rec.charge_time_min
                                                  and 0 < rec.charge_time_min < rec.duration_min) else 0.0
        if charge_s and not self._charge_done:
            # the 80 % SOC checkpoint of the protocol: the charge step (9-13 min) has ended, the IR
            # pulse has been taken; the observation host reports without the acquisition hold
            await self.clock.sleep_physical(charge_s)
            self._charge_done = True
            phys_end = self.clock.phys()
            ev = CycleEvent(self.channel, self.cell.cell_id, self._idx, rec, phys_start, phys_end,
                            wall_start, self.clock.wall(), 0.0, phase="charge")
            self._phys_cursor = phys_end
            return ev
        await self.clock.sleep_physical(max(rec.duration_min * 60.0 - (charge_s if self._charge_done else 0.0), 0.0))
        self._charge_done = False
        wait = 0.0
        if daq_lock is not None and daq_hold_phys_s > 0:
            t = self.clock.wall()
            async with daq_lock:
                wait = self.clock.wall() - t
                await self.clock.sleep_physical(daq_hold_phys_s)
        wall_end = self.clock.wall()
        phys_end = self.clock.phys()
        ev = CycleEvent(self.channel, self.cell.cell_id, self._idx, rec, phys_start, phys_end,
                        wall_start, wall_end, wait)
        self._phys_cursor = phys_end
        self._idx += 1
        return ev
