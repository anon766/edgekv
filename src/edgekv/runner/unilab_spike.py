"""M0b spike: drive a real UniLabOS host (vendored v0.11.3) over its REST API and record what
happens (docs/17 §4). Nothing here depends on the Bohrium cloud: the host is started against
a stub that answers 404 to everything, and only plain-argument workbench actions are sent.

    python -m edgekv.runner.unilab_spike stub --port 48197            # the 404 cloud stub
    python -m edgekv.runner.unilab_spike drive --host http://127.0.0.1:8002 --out spike.json

The driver reuses `protocol.executor.UniLabOSHostAdapter` (what the campaign would use) and
records per action: accepted?, status code path, wall latency, result payload. The outcome
decides whether later cycler status/submit actions route through the real host or stay
interface-compatible only (plan §4)."""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from edgekv.runner.clock import CampaignClock
from edgekv.runner.protocol.executor import UniLabOSHostAdapter


class HostAdapter(UniLabOSHostAdapter):
    """The host wraps every answer as {code, message, data: {jobId, status, result}}
    (unilabos/app/model.py JobAddResp / JobStatusResp). The base adapter reads the job id
    and status at the top level; this unwraps `data` and keeps code/message for the record.
    (To be folded into the base adapter once no queued job imports runner/.)"""

    @staticmethod
    def _unwrap(resp: dict) -> dict:
        data = resp.get("data") if isinstance(resp, dict) else None
        if isinstance(data, dict):
            return {**data, "_code": resp.get("code"), "_message": resp.get("message")}
        return resp

    def _post(self, path, body):
        return self._unwrap(super()._post(path, body))

    def _get(self, path):
        return self._unwrap(super()._get(path))

# Plain-argument actions of unilabos/devices/virtual/workbench.py (no Resource goals), in a
# workflow order: materials -> arm moves one to a heating station -> heat -> move to output.
# `sample_uuids` is NOT a goal field: the host derives it (a dict) from `sample_material`; passing a
# list made every action run to completion and then fail building its result (job 14033213).
SPIKE_ACTIONS = [
    ("workbench_1", "prepare_materials", {"count": 2}),
    ("workbench_1", "move_to_heating_station", {"material_number": 1}),
    ("workbench_1", "start_heating", {"station_id": 1, "material_number": 1}),
    ("workbench_1", "move_to_output", {"station_id": 1, "material_number": 1}),   # 14032843: station_id is required
]


def stub(port: int) -> None:
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            print(f"[stub] {self.command} {self.path}", flush=True)

        def _404(self):
            body = b'{"code":404,"msg":"offline stub: no Bohrium cloud"}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_GET = do_POST = do_PUT = do_DELETE = _404
    print(f"[stub] 404 cloud on :{port}", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()


def _get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_host(base: str, timeout_s: float, device_id: str = "workbench_1") -> dict:
    """The REST server answers before the host node has initialised its devices: job 14032843
    posted its first job 2 s early and got "Host node not initialized" (a jobId whose status
    stays 0 forever). Ready = `/api/v1/devices/<device>/actions` lists the device's actions."""
    t0 = time.time()
    last = None
    http_up = None
    while time.time() - t0 < timeout_s:
        try:
            resp = _get_json(f"{base}/api/v1/devices/{device_id}/actions")
            http_up = http_up or time.time() - t0
            data = resp.get("data") if isinstance(resp, dict) else None
            names = []
            if isinstance(data, list):
                names = [a.get("name") if isinstance(a, dict) else a for a in data]
            elif isinstance(data, dict):
                names = list(data.get("actions", data).keys()) if isinstance(data.get("actions", data), dict) else list(data)
            if names:
                return {"up": True, "http_up_after_s": http_up, "ready_after_s": time.time() - t0,
                        "device": device_id, "actions": names}
            last = f"actions empty: {str(resp)[:200]}"
        except urllib.error.HTTPError as e:
            http_up = http_up or time.time() - t0
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            last = repr(e)
        time.sleep(2)
    return {"up": False, "after_s": time.time() - t0, "error": last, "http_up_after_s": http_up}


async def drive(host: str, out: pathlib.Path, timeout_s: float, startup_wait_s: float) -> dict:
    rec = {"host": host, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wait": wait_host(host, startup_wait_s),
           "actions": []}
    if not rec["wait"]["up"]:
        out.write_text(json.dumps(rec, indent=1))
        return rec
    print(f"host ready after {rec['wait']['ready_after_s']:.0f} s; {len(rec['wait']['actions'])} actions on workbench_1", flush=True)
    try:
        rec["devices"] = _get_json(f"{host}/api/v1/devices", 10).get("data")
    except Exception as e:  # noqa: BLE001
        rec["devices"] = repr(e)
    ad = HostAdapter(host, timeout_s=timeout_s, poll_s=0.5)
    clock = CampaignClock(1.0)
    for dev, action, goal in SPIKE_ACTIONS:
        t0 = time.time()
        r = await ad.run(dev, action, goal, clock)
        rec["actions"].append({"device_id": dev, "action": action, "goal": goal, "status": r.status,
                               "error": r.error, "wall_s": time.time() - t0,
                               "result": r.result if isinstance(r.result, (dict, list, str, int, float, type(None))) else str(r.result)})
        print(f"{action:<26} {r.status:<9} {time.time()-t0:7.2f} s  {r.error or ''}", flush=True)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out.write_text(json.dumps(rec, indent=1, default=str))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stub")
    s.add_argument("--port", type=int, default=48197)
    d = sub.add_parser("drive")
    d.add_argument("--host", default="http://127.0.0.1:8002")
    d.add_argument("--out", required=True)
    d.add_argument("--timeout-s", type=float, default=180.0)
    d.add_argument("--startup-wait-s", type=float, default=900.0)
    a = ap.parse_args()
    if a.cmd == "stub":
        stub(a.port)
    else:
        asyncio.run(drive(a.host, pathlib.Path(a.out), a.timeout_s, a.startup_wait_s))


if __name__ == "__main__":
    main()
