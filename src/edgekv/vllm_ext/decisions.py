"""The plugin's own record of what it decided and why: decisions.jsonl in the run directory.

vLLM gives a connector no per-request return channel to the client, so the orchestrator joins
this file to requests.jsonl on (session_id, ordinal) afterwards. One line per event:

  {"t": wall monotonic, "wall": epoch, "sid", "ordinal", "event", "chunks", "bytes", "reason", ...estimates}

Events: retain | retain_no_pressure | offload_now | drop_mark | writeback | release | drop |
jit_armed | jit_fired | jit_skipped | fetch_on_return | recompute_on_return | store_skipped |
job_done | nothing_resident. Buffered, flushed once per scheduler step (and at shutdown).
"""
from __future__ import annotations

import json
import pathlib
import time
from collections import Counter


class DecisionLog:
    def __init__(self, path: pathlib.Path | str | None, clock=time.monotonic):
        self.path = pathlib.Path(path) if path else None
        self.clock = clock
        self._buf: list[str] = []
        self.counts: Counter = Counter()
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a")

    def log(self, event: str, sid: str | None = None, ordinal: int | None = None, chunks: int = 0,
            nbytes: int = 0, reason: str = "", **extra) -> None:
        self.counts[event] += 1
        rec = {"t": self.clock(), "wall": time.time(), "sid": sid, "ordinal": ordinal, "event": event,
               "chunks": chunks, "bytes": nbytes, "reason": reason}
        rec.update(extra)
        self._buf.append(json.dumps(rec, default=_jsonable))
        if len(self._buf) >= 256:
            self.flush()

    def flush(self) -> None:
        if self._fh is not None and self._buf:
            self._fh.write("\n".join(self._buf) + "\n")
            self._fh.flush()
        self._buf.clear()

    def close(self) -> None:
        self.flush()
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def summary(self) -> dict:
        return dict(self.counts)


def _jsonable(o):
    if isinstance(o, (bytes, bytearray)):
        return o.hex()
    if isinstance(o, set):
        return sorted(o, key=str)
    return str(o)
