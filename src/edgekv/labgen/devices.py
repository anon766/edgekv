"""Standalone, ROS2-free lab-instrument simulation for labgen.

UniLabOS (third_party/Uni-Lab-OS) is GPL-3.0 and its virtual devices require rclpy
(real ROS2), which is not a dependency this project can add. Per CONTRIBUTING.md
("read it, cite it, reimplement"), this module is an original reimplementation of
the concepts UniLabOS's virtual devices and workbench.py demonstrate:

  - a device that executes one named action for a duration and reports Idle/Busy
  - a shared instrument that only one workflow can hold at a time (workbench.py's
    `_arm_lock` pattern, reimplemented with asyncio.Lock instead of threading.Lock)
  - a human-in-the-loop gate (UniLabOS's `manual_confirm` action: NodeType.MANUAL_CONFIRM,
    `always_free=True` -- it blocks the workflow but not a device slot, with its own
    timeout/heartbeat semantics)

Durations are drawn from the same literature-cited regimes already in
src/edgekv/traces/retime.py, not invented here.
"""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import Enum

from edgekv.traces.retime import REGIMES, Regime


class DeviceStatus(str, Enum):
    IDLE = "Idle"
    BUSY = "Busy"


@dataclass
class Device:
    """A shared lab instrument. Only one action runs on it at a time -- a second
    caller awaiting `run` blocks until the first finishes, mirroring workbench.py's
    arm lock, generalized to any instrument rather than one hardcoded arm.

    `speed_factor` compresses wall-clock wait time for live/watchable demo runs
    (a lab_slow step can be 4 real hours) -- it never touches the *recorded*
    duration, which stays the true, literature-cited value for downstream trace
    consumers. Use speed_factor=1.0 for offline trace generation, where nothing
    needs to actually be waited on in real time."""

    device_id: str
    regime: Regime
    status: DeviceStatus = DeviceStatus.IDLE
    speed_factor: float = 1.0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def run(self, action: str, rng: random.Random) -> float:
        """Execute `action` on this device. Returns the TRUE elapsed time (queue
        wait + service time), unscaled, for recording in a ToolCall."""
        queue_start = time.monotonic()
        async with self._lock:
            wait_s = (time.monotonic() - queue_start) * self.speed_factor
            self.status = DeviceStatus.BUSY
            duration_s = self.regime.sample(rng)
            try:
                if self.speed_factor > 0:
                    await asyncio.sleep(duration_s / self.speed_factor)
            finally:
                self.status = DeviceStatus.IDLE
        return wait_s + duration_s


@dataclass
class HumanGate:
    """A manual-confirmation step. Unlike Device.run, this never holds an instrument
    -- it only blocks the workflow, matching UniLabOS's `always_free=True` semantics
    for NodeType.MANUAL_CONFIRM. Most confirmations are quick; a minority run long,
    approaching the timeout -- a bimodal shape, not a lab-physics log-normal."""

    timeout_s: float = 3600.0
    quick_p10_s: float = 5.0
    quick_p90_s: float = 90.0
    slow_fraction: float = 0.1
    speed_factor: float = 1.0

    async def run(self, rng: random.Random) -> float:
        if rng.random() < self.slow_fraction:
            duration_s = rng.uniform(self.timeout_s * 0.5, self.timeout_s)
        else:
            quick = Regime("human_quick", self.quick_p10_s, self.quick_p90_s, "modeled, not measured")
            duration_s = quick.sample(rng)
        if self.speed_factor > 0:
            await asyncio.sleep(duration_s / self.speed_factor)
        return duration_s


def default_device_pool(speed_factor: float = 1.0) -> dict[str, Device]:
    """One shared instrument per role in the example Grignard-style workflow.
    Two concurrent sessions running the same protocol will contend for these same
    Device objects if the caller passes the same pool to both."""
    return {
        "liquid_handler": Device("liquid_handler", REGIMES["lab_fast"], speed_factor=speed_factor),
        "heatchill": Device("heatchill", REGIMES["lab_slow"], speed_factor=speed_factor),
        "filter_station": Device("filter_station", REGIMES["lab_mid"], speed_factor=speed_factor),
        "dryer": Device("dryer", REGIMES["lab_mid"], speed_factor=speed_factor),
    }
