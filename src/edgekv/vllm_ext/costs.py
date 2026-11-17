"""The offline half of the design: B(n), R(n), U(n), F(n) and the gates derived from them.

Every constant comes from calibration/ through edgekv.sim.cost (never a literal here); the
plugin dumps the table it used next to the run (cost_table.json) so a decision can always be
traced to the numbers behind it.

Units: n is a number of OFFLOAD CHUNKS (64 tokens each by default = one AgentX block); all
times are wall seconds of the emulated system. The link tier is scaled by the time compression
K (rates x K), so U and F are divided by K here to match what the server actually experiences;
R is measured prefill time and is not scaled (docs/17 §8.2 rules).
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

from ..sim.cost import kv_bytes, load_calibration, load_link, recompute_time


@dataclass
class CostTables:
    calibration: str = "pace_gpu"
    model: str = "qwen2.5-7b"
    device: str = "server_gpu"
    link_profile: str = "campus_wan_phoenix"
    K: float = 1.0
    recompute_scale: float = 1.0
    chunk_tokens: int = 64
    kv_bytes_per_chunk: int | None = None     # from the live vLLM spec when available (aligned bytes)
    amortisation_k: float = 2.0

    def __post_init__(self):
        self.calib, self.calib_sha = load_calibration(self.calibration)
        self.link = load_link(self.link_profile)
        if self.kv_bytes_per_chunk is None:
            self.kv_bytes_per_chunk = int(kv_bytes(self.chunk_tokens, self.model, self.calib))

    # --- B, R, U, F ------------------------------------------------------------------------
    def bytes(self, n_chunks: int) -> float:
        return n_chunks * self.kv_bytes_per_chunk

    def recompute_s(self, n_chunks: int) -> float:
        if n_chunks <= 0:
            return 0.0
        return self.recompute_scale * recompute_time(n_chunks * self.chunk_tokens, self.device, self.calib)

    def upload_s(self, n_chunks: int, backlog_up_s: float = 0.0) -> float:
        if n_chunks <= 0:
            return 0.0
        return backlog_up_s + self.link.transfer_time(self.bytes(n_chunks), "up") / self.K

    def fetch_s(self, n_chunks: int, backlog_down_s: float = 0.0) -> float:
        if n_chunks <= 0:
            return 0.0
        return backlog_down_s + self.link.transfer_time(self.bytes(n_chunks), "down") / self.K

    # --- gates (the lookup-table columns) -------------------------------------------------
    def fetch_eligible(self, n_chunks: int, backlog_down_s: float = 0.0) -> bool:
        """F(n) < R(n): fetching the KV back beats re-prefilling it."""
        return self.fetch_s(n_chunks, backlog_down_s) < self.recompute_s(n_chunks)

    def preserve_eligible(self, n_chunks: int, backlog_up_s: float = 0.0, backlog_down_s: float = 0.0) -> bool:
        """U(n) + F(n) < R(n): the round trip beats re-prefilling."""
        return self.upload_s(n_chunks, backlog_up_s) + self.fetch_s(n_chunks, backlog_down_s) < self.recompute_s(n_chunks)

    def d_min_s(self, n_chunks: int) -> float:
        """Shortest declared stall that amortises an offload: k x (U + F), unloaded."""
        return self.amortisation_k * (self.upload_s(n_chunks) + self.fetch_s(n_chunks))

    def amortised(self, n_chunks: int, declared_s: float | None) -> bool:
        return declared_s is not None and declared_s >= self.d_min_s(n_chunks)

    # --- the table itself ------------------------------------------------------------------
    def table(self, max_chunks: int, step: int = 16) -> dict:
        rows = []
        for n in range(step, max_chunks + 1, step):
            rows.append({"chunks": n, "tokens": n * self.chunk_tokens, "bytes": self.bytes(n),
                         "R_s": self.recompute_s(n), "U_s": self.upload_s(n), "F_s": self.fetch_s(n),
                         "d_min_s": self.d_min_s(n), "fetch_eligible": self.fetch_eligible(n),
                         "preserve_eligible": self.preserve_eligible(n)})
        return {"calibration": self.calibration, "calibration_sha256": self.calib_sha, "model": self.model,
                "device": self.device, "link_profile": self.link_profile, "link_measured": self.link.measured,
                "K": self.K, "recompute_scale": self.recompute_scale, "chunk_tokens": self.chunk_tokens,
                "kv_bytes_per_chunk": self.kv_bytes_per_chunk, "amortisation_k": self.amortisation_k, "rows": rows}

    def dump(self, path: pathlib.Path, max_chunks: int = 2048) -> None:
        path.write_text(json.dumps(self.table(max_chunks), indent=1))
