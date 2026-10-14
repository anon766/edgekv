"""recorder JSONL -> traces.schema Sessions (+ TraceMeta).

Hashes are recomputed from the recorded token ids at the requested block size (16 = vLLM's,
64 = the AgentX/E2 convention). arrival_time is the physical clock by default."""
from __future__ import annotations

import gzip
import json
import pathlib
from collections import defaultdict

from edgekv.runner.manifest import RunManifest
from edgekv.traces.hashing import block_hashes
from edgekv.traces.schema import Request, Session, ToolCall, TraceMeta


def read_rows(run_dir: str | pathlib.Path) -> list[dict]:
    d = pathlib.Path(run_dir)
    p = d / "requests.jsonl.gz"
    if p.exists():
        with gzip.open(p, "rt") as f:
            return [json.loads(l) for l in f if l.strip()]
    p = d / "requests.jsonl"
    return [json.loads(l) for l in p.open() if l.strip()]


def sessions_from_rows(rows: list[dict], tok_per_block: int = 16, clock: str = "physical",
                       include_warmup: bool = False) -> list[Session]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("warmup") and not include_warmup:
            continue
        if r.get("status") != "ok":
            continue
        by[r["session_id"]].append(r)
    t0 = min((r["submit_timestamp"] for rs in by.values() for r in rs), default=0.0)
    out = []
    for sid, rs in by.items():
        rs.sort(key=lambda r: r["submit_timestamp"])
        reqs = []
        for i, r in enumerate(rs):
            t = r["phys_arrival_s"] if clock == "physical" else r["submit_timestamp"] - t0
            tcs = []
            for tc in r.get("tool_calls", []):
                tcs.append(ToolCall(tc["name"], tc["phys_start_s"] if clock == "physical" else tc["phys_start_s"],
                                    tc["phys_duration_s"] if clock == "physical" else tc["wall_duration_s"],
                                    tc.get("status", "ok"), wall_duration_s=tc.get("wall_duration_s"),
                                    device_id=tc.get("device_id")))
            reqs.append(Request(
                session_id=sid, round_idx=i, arrival_time=t,
                block_hashes=block_hashes(r.get("prompt_token_ids") or [], tok_per_block),
                input_tokens=int(r.get("server_prompt_tokens") or r.get("prompt_len") or 0),
                output_tokens=int(r.get("server_completion_tokens") or r.get("output_len_actual") or 0),
                cached_prefix_tokens=r.get("server_cached_prompt_tokens"),
                tool_calls=tcs,
                llm_latency_s=(r.get("total_duration_ms") or 0.0) / 1000.0,
                ttft_s=(r["first_token_ms"] / 1000.0) if r.get("first_token_ms") is not None else None,
                wall_time=r["submit_timestamp"], role=r.get("role"), prompt_sha=r.get("prompt_sha"),
                request_id=r.get("request_id")))
        out.append(Session(sid, reqs[0].arrival_time if reqs else 0.0, reqs))
    out.sort(key=lambda s: s.start_time)
    return out


def meta_from_run(run_dir: str | pathlib.Path, tok_per_block: int, clock: str) -> TraceMeta:
    m = RunManifest.load(run_dir)
    lic = m.dataset.get("licence") if isinstance(m.dataset, dict) else None
    return TraceMeta(name=m.run, source_url="executed run (see run_manifest)", sha256="",
                     license=json.dumps(lic)[:200] if lic else "see manifest",
                     tok_per_block=tok_per_block, hashing="global", retimed_as=None,
                     time_compression=float(m.campaign.get("K", 1.0)), clock=clock,
                     run_manifest=str(pathlib.Path(run_dir) / "manifest.json"))
