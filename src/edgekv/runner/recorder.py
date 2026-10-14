"""Per-request and per-metric recording.

One JSONL row per LLM request, a superset of `session_runner`'s record (so
`edgekv.calib.apc_sim.replay_concurrent` runs unchanged on our logs), plus the fields the
converter and the comparison need: both clocks, token ids, 16-token block hashes, the
session's full-block common prefix with its previous prompt+output, the tool call that
preceded the request, and the engine's own cached-token count. Prompts are stored once per
sha in prompts/ so any row can be re-rendered. `/metrics` is scraped on a timer into
metrics.jsonl (prefix-cache queries/hits, preemptions, cache usage, running/waiting).
"""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import pathlib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from edgekv.runner.agents.llm import ChatResult, canonical_messages_sha
from edgekv.runner.clock import CampaignClock
from edgekv.traces.hashing import block_hashes, common_prefix_tokens

VLLM_BLOCK = 16
_METRIC_RE = re.compile(r"^vllm:(prefix_cache_queries|prefix_cache_hits|num_preemptions|gpu_cache_usage_perc|"
                        r"kv_cache_usage_perc|num_requests_running|num_requests_waiting)(?:_total)?\{[^}]*\}\s+([0-9.eE+-]+)")


@dataclass
class ToolCallRecord:
    name: str
    device_id: str | None
    phys_start_s: float
    phys_duration_s: float
    wall_duration_s: float
    status: str = "ok"
    args_sha: str | None = None


@dataclass
class PendingRecord:
    session_id: str
    role: str
    round_idx: int
    messages: list[dict]
    prompt_sha: str
    phys_arrival_s: float
    tool_calls: list[ToolCallRecord]
    extra: dict = field(default_factory=dict)


class RequestRecorder:
    def __init__(self, run_dir: str | pathlib.Path, clock: CampaignClock, kv_cache_memory_bytes: int | None = None,
                 max_num_seqs: int | None = None, tok_per_block: int = VLLM_BLOCK, store_prompts: bool = True):
        self.dir = pathlib.Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "prompts").mkdir(exist_ok=True)
        self.clock = clock
        self.kv_bytes = kv_cache_memory_bytes
        self.max_num_seqs = max_num_seqs
        self.tpb = tok_per_block
        self.store_prompts = store_prompts
        self._f = (self.dir / "requests.jsonl").open("a")
        self._last_ids: dict[str, list[int]] = {}       # session -> prompt+output ids of previous request
        self._round: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self.n_rows = 0

    def start(self, session_id: str, role: str, messages: list[dict], tool_calls: list[ToolCallRecord] | None = None,
              extra: dict | None = None) -> PendingRecord:
        sha = canonical_messages_sha(messages)
        if self.store_prompts:
            p = self.dir / "prompts" / f"{sha}.json"
            if not p.exists():
                p.write_text(json.dumps(messages))
        r = self._round.get(session_id, 0)
        return PendingRecord(session_id, role, r, messages, sha, self.clock.phys(), list(tool_calls or []), dict(extra or {}))

    async def finish(self, pend: PendingRecord, res: ChatResult, warmup: bool = False) -> dict:
        prev = self._last_ids.get(pend.session_id, [])
        prefix_len = common_prefix_tokens(prev, res.prompt_token_ids, self.tpb) if prev and res.prompt_token_ids else 0
        row = {
            "session_id": pend.session_id, "round_idx": pend.round_idx, "request_id": res.request_id, "role": pend.role,
            "submit_timestamp": res.submit_wall, "post_timestamp": res.submit_wall,
            "first_token_timestamp": res.first_token_wall, "complete_timestamp": res.done_wall,
            "first_token_ms": (res.ttft_s * 1000.0) if res.ttft_s == res.ttft_s else None,
            "total_duration_ms": res.latency_s * 1000.0,
            "phys_arrival_s": pend.phys_arrival_s,
            "prompt_len": res.prompt_tokens, "prefix_len": prefix_len, "input_len": max(res.prompt_tokens - prefix_len, 0),
            "output_len_target": None, "output_len_actual": res.completion_tokens,
            "finish_reason": res.finish_reason, "status": "ok" if not res.error else "error", "error": res.error,
            "server_prompt_tokens": res.prompt_tokens, "server_completion_tokens": res.completion_tokens,
            "server_cached_prompt_tokens": res.cached_tokens,
            "server_uncached_prompt_tokens": (res.prompt_tokens - res.cached_tokens) if res.cached_tokens is not None else None,
            "server_prefix_hit_rate": (res.cached_tokens / res.prompt_tokens) if (res.cached_tokens is not None and res.prompt_tokens) else None,
            "prompt_sha": pend.prompt_sha,
            "prompt_token_ids_sha": hashlib.sha256(json.dumps(res.prompt_token_ids).encode()).hexdigest() if res.prompt_token_ids else None,
            "prompt_token_ids": res.prompt_token_ids, "output_token_ids": res.output_token_ids,
            "block_hashes_16": block_hashes(res.prompt_token_ids, self.tpb) if res.prompt_token_ids else [],
            "tool_calls": [asdict(t) for t in pend.tool_calls],
            "kv_cache_memory_bytes": self.kv_bytes, "max_num_seqs": self.max_num_seqs, "warmup": warmup,
            "parsed_ok": res.parsed is not None,
        }
        row.update(pend.extra)
        async with self._lock:
            self._f.write(json.dumps(row) + "\n")
            self._f.flush()
            self.n_rows += 1
            if not warmup:
                self._last_ids[pend.session_id] = list(res.prompt_token_ids) + list(res.output_token_ids)
                self._round[pend.session_id] = pend.round_idx + 1
        return row

    def close(self, gzip_output: bool = True) -> None:
        self._f.close()
        if gzip_output:
            src = self.dir / "requests.jsonl"
            with src.open("rb") as fi, gzip.open(self.dir / "requests.jsonl.gz", "wb") as fo:
                fo.writelines(fi)
            src.unlink()


class MetricsScraper:
    def __init__(self, base_url: str, run_dir: str | pathlib.Path, every_s: float = 10.0):
        self.url = base_url.rstrip("/") + "/metrics"
        self.path = pathlib.Path(run_dir) / "metrics.jsonl"
        self.every = every_s
        self.rows: list[dict] = []

    @staticmethod
    def parse(text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for line in text.splitlines():
            m = _METRIC_RE.match(line)
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
        return out

    async def scrape_once(self, client: httpx.AsyncClient) -> dict | None:
        try:
            r = await client.get(self.url, timeout=10.0)
            if r.status_code != 200:
                return None
            d = self.parse(r.text)
            d["t_wall"] = time.time()
            with self.path.open("a") as f:
                f.write(json.dumps(d) + "\n")
            self.rows.append(d)
            return d
        except (httpx.HTTPError, OSError):
            return None

    async def run(self, stop: asyncio.Event) -> None:
        async with httpx.AsyncClient() as client:
            while not stop.is_set():
                await self.scrape_once(client)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self.every)
                except asyncio.TimeoutError:
                    pass
            await self.scrape_once(client)
