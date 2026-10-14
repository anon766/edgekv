"""Read and write schema.py traces as JSON.

Forward- and backward-tolerant on purpose: a trace written before a field existed must
still load (the field takes its default), and a trace written by a newer recorder must
not break an older reader (unknown keys are dropped, and a warning names them).
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import warnings
from typing import Any

from .schema import Request, Session, ToolCall, TraceMeta


def _from_dict(cls, d: dict[str, Any]):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        warnings.warn(f"{cls.__name__}: dropping unknown fields {sorted(unknown)}", stacklevel=3)
    return cls(**{k: v for k, v in d.items() if k in names})


def session_from_dict(d: dict[str, Any]) -> Session:
    reqs = []
    for r in d.get("requests", []):
        r = dict(r)
        r["tool_calls"] = [_from_dict(ToolCall, t) for t in r.get("tool_calls", [])]
        reqs.append(_from_dict(Request, r))
    d = dict(d)
    d["requests"] = reqs
    return _from_dict(Session, d)


def dump_trace(path: str | pathlib.Path, sessions: list[Session], meta: TraceMeta | None = None) -> None:
    doc: dict[str, Any] = {"sessions": [dataclasses.asdict(s) for s in sessions]}
    if meta is not None:
        doc["meta"] = dataclasses.asdict(meta)
    pathlib.Path(path).write_text(json.dumps(doc))


def load_trace(path: str | pathlib.Path) -> tuple[list[Session], TraceMeta | None]:
    """Accepts both the {"meta":..., "sessions":[...]} document and the bare list of
    sessions that experiments/E3-lab-workload/grignard_2session_trace.json uses."""
    doc = json.loads(pathlib.Path(path).read_text())
    if isinstance(doc, list):
        return [session_from_dict(s) for s in doc], None
    meta = _from_dict(TraceMeta, doc["meta"]) if doc.get("meta") else None
    return [session_from_dict(s) for s in doc["sessions"]], meta
