"""Executors: where an action actually runs.

EmulatedExecutor dispatches to our replay-backed devices. UniLabOSHostAdapter forwards a
plain-argument action to a real UniLabOS host over its local REST API (port 8002:
POST /api/v1/job/add, GET /api/v1/job/{id}/status) and refuses Resource-typed actions,
which in UniLabOS 0.11.3 resolve vessels through the Bohrium cloud and cannot run offline.
Both return the same ActionResult, with physical and wall durations, so a trace does not
depend on which executor produced it.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from edgekv.runner.clock import CampaignClock
from edgekv.runner.protocol.actions import ActionSpec


@dataclass
class ActionResult:
    status: str                    # SUCCEEDED | ABORTED | REFUSED
    result: Any
    phys_duration_s: float
    wall_duration_s: float
    error: str | None = None


class Executor:
    async def run(self, device_id: str, action: str, goal: dict[str, Any], clock: CampaignClock) -> ActionResult:
        raise NotImplementedError


class EmulatedExecutor(Executor):
    def __init__(self, devices: dict[str, Any]):
        self.devices = devices

    async def run(self, device_id: str, action: str, goal: dict[str, Any], clock: CampaignClock) -> ActionResult:
        t0w, t0p = clock.wall(), clock.phys()
        try:
            dev = self.devices[device_id]
            fn = getattr(dev, action)
            out = fn(**goal)
            if asyncio.iscoroutine(out):
                out = await out
            return ActionResult("SUCCEEDED", out, clock.phys() - t0p, clock.wall() - t0w)
        except Exception as e:  # noqa: BLE001
            return ActionResult("ABORTED", None, clock.phys() - t0p, clock.wall() - t0w, repr(e))


# UniLabOS job status codes (unilabos/app/web/controller.py)
_STATUS = {0: "UNKNOWN", 1: "ACCEPTED", 2: "EXECUTING", 3: "CANCELING", 4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}


class UniLabOSHostAdapter(Executor):
    """Drive a running UniLabOS host (`unilab -g <graph> ... --port 8002`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8002", registry: dict[str, ActionSpec] | None = None,
                 poll_s: float = 0.5, timeout_s: float = 600.0):
        self.base = base_url.rstrip("/")
        self.registry = registry or {}
        self.poll_s = poll_s
        self.timeout_s = timeout_s

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    def _get(self, path: str) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base}{path}", timeout=30) as r:
            return json.loads(r.read().decode())

    async def run(self, device_id: str, action: str, goal: dict[str, Any], clock: CampaignClock) -> ActionResult:
        spec = self.registry.get(action)
        t0w, t0p = clock.wall(), clock.phys()
        if spec is not None and spec.resource_typed:
            return ActionResult("REFUSED", None, 0.0, 0.0,
                                f"{action} takes a UniLabOS Resource goal, which needs the Bohrium material service; not runnable offline")
        try:
            acc = await asyncio.to_thread(self._post, "/api/v1/job/add",
                                          {"device_id": device_id, "action": action, "action_args": goal, "sample_material": {}})
            job_id = acc.get("jobId") or acc.get("job_id") or acc.get("id")
            deadline = time.time() + self.timeout_s
            while time.time() < deadline:
                st = await asyncio.to_thread(self._get, f"/api/v1/job/{job_id}/status")
                code = int(st.get("status", 0))
                if code in (4, 5, 6):
                    return ActionResult(_STATUS[code], st.get("result"), clock.phys() - t0p, clock.wall() - t0w,
                                        None if code == 4 else _STATUS[code])
                await asyncio.sleep(self.poll_s)
            return ActionResult("ABORTED", None, clock.phys() - t0p, clock.wall() - t0w, "timeout")
        except (urllib.error.URLError, OSError, ValueError) as e:
            return ActionResult("ABORTED", None, clock.phys() - t0p, clock.wall() - t0w, repr(e))
