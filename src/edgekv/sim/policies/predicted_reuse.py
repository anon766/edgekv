"""Mechanism proxy for CacheWise (arXiv 2606.16824; code not released). NOT CacheWise.

What the paper does (docs/02-sota-matrix.md row, verified 2026-10-13): predict each
session's REMAINING time to next reuse from the tool call it just made (tool name plus
TF-IDF of its arguments, KMeans-clustered; per-cluster duration distributions learned
offline on 80 % of sessions); keep resident KV in a heap keyed by predicted reuse and
evict the furthest: an explicit Belady approximation. Refreshed every three engine
iterations. Evaluated on coding agents whose tool calls are seconds to a few minutes.

How it maps onto this engine:

  predicted reuse -> on `on_tool_call_start` the session's return is predicted at
                     t + d(session). Two predictors:
                       ewma   per-session EWMA of the session's own past gaps (alpha 0.5),
                              seeded with 0.3 s, the coding trace's median tool round. AgentX
                              carries no tool names, so there is no metadata to cluster on;
                              a session's own history is the stand-in for CacheWise's
                              per-cluster duration model. (A single global predictor would
                              give every stalled session the same remaining time and the
                              policy would collapse to LRU.)
                       known  the true duration of the current step (engine `oracle_stalls`):
                              what a lab orchestrator that schedules the step can declare.
                              This is the "duration is known, not predicted" arm, the
                              headroom a timescale-aware retention policy has.
  eviction        -> among the `pool` least-recently-used leaves of the tier, evict the
                     block whose holders' predicted return is furthest away. A block held
                     by a session that is not stalled is about to be used (key = now); an
                     orphan block keys on its last touch (LRU behaviour).
  refresh         -> predictions are read at eviction time, so they are always current.

Not expressed: prefix-aware shortest-job-first scheduling (the engine has no scheduler
in the run; T4's GPU post-pass offers `--gpu-model sjf` for that ablation), the CPU
offload variant (Fig. 18), and the metadata clustering itself.
"""
from __future__ import annotations

from .base import Decision
from .lru_leaf import LRULeafDrop

CODING_MEDIAN_GAP_S = 0.304     # calibration/tool_latency.yaml p50 per-round tool time
EWMA_ALPHA = 0.5


class PredictedReuseDrop(LRULeafDrop):
    """Evict the block whose session is predicted to return furthest in the future."""

    def __init__(self, predictor: str = "ewma", pool: int = 256, sim=None):
        super().__init__(sim)
        if predictor not in ("ewma", "known"):
            raise ValueError(predictor)
        self.predictor = predictor
        self.name = f"pred-reuse-{predictor}"
        self.pool = pool
        self.ewma: dict = {}             # sid -> smoothed gap
        self.stall_start: dict = {}      # sid -> t
        self.predicted: dict = {}        # sid -> predicted return time
        self.pred_dur: dict = {}         # sid -> predicted duration (for the error stat)
        # stats
        self.n_pred = 0
        self.log_ratio_abs_sum = 0.0     # sum |ln(pred / actual)|
        self.over = 0                    # predicted longer than actual
        self.under = 0
        self.victim_calls = 0
        self.evicted_stalled = 0
        self.evicted_active = 0

    def _predict(self, sid, expected) -> float:
        if self.predictor == "known":
            # None = the engine has no next arrival for this session (its last request):
            # the orchestrator knows the session is finished, so its KV is never needed.
            # The registry runs this arm with oracle_stalls=True (ORACLE_POLICIES).
            return float("inf") if expected is None else float(expected)
        return self.ewma.get(sid, CODING_MEDIAN_GAP_S)

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        d = self._predict(session_id, expected_duration)
        self.stall_start[session_id] = t
        self.pred_dur[session_id] = d
        self.predicted[session_id] = t + d

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        t0 = self.stall_start.pop(session_id, None)
        self.predicted.pop(session_id, None)
        d = self.pred_dur.pop(session_id, None)
        if t0 is None:
            return
        actual = max(0.0, t - t0)
        if d is not None and actual > 0 and d > 0:
            import math
            self.n_pred += 1
            self.log_ratio_abs_sum += abs(math.log(d / actual))
            if d > actual:
                self.over += 1
            elif d < actual:
                self.under += 1
        if self.predictor == "ewma":
            prev = self.ewma.get(session_id, CODING_MEDIAN_GAP_S)
            self.ewma[session_id] = EWMA_ALPHA * actual + (1 - EWMA_ALPHA) * prev

    def _key(self, cache, b, t: float) -> float:
        nd = cache.node[b]
        if not nd.sess:
            return nd.last                      # orphan: LRU order
        best = None
        for s in nd.sess:
            v = self.predicted.get(s, t)        # not stalled: about to be used
            if best is None or v < best:
                best = v                        # a block is needed when its EARLIEST holder returns
        return best

    def select_victim(self, cache, tier: str, t: float):
        self.victim_calls += 1
        pool = self.sample_leaves(cache, self.pool, tier=tier)
        if not pool:
            return super().select_victim(cache, tier, t)
        best, best_v = None, None
        for b in pool:                          # pool is LRU-ordered: ties go to the least recent
            v = self._key(cache, b, t)
            if best_v is None or v > best_v:
                best, best_v = b, v
        if any(s in self.stall_start for s in cache.node[best].sess):
            self.evicted_stalled += 1
        else:
            self.evicted_active += 1
        return best

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")

    def summary(self) -> dict:
        import math
        return {"predictions": self.n_pred,
                "median_abs_log_ratio_proxy": (self.log_ratio_abs_sum / self.n_pred) if self.n_pred else None,
                "mean_abs_factor": math.exp(self.log_ratio_abs_sum / self.n_pred) if self.n_pred else None,
                "over": self.over, "under": self.under,
                "victim_calls": self.victim_calls, "evicted_stalled": self.evicted_stalled,
                "evicted_active": self.evicted_active}
