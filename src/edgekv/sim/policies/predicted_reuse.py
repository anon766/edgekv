"""Mechanism proxy for CacheWise (arXiv 2606.16824; code not released). NOT CacheWise.

What the paper does (docs/02-sota-matrix.md row, verified 2026-10-13): predict each
session's REMAINING time to next reuse from the tool call it just made (tool name plus
TF-IDF of its arguments, KMeans-clustered; per-cluster duration distributions learned
offline on 80 % of sessions); keep resident KV in a heap keyed by predicted reuse and
evict the furthest: an explicit Belady approximation. Refreshed every three engine
iterations. Evaluated on coding agents whose tool calls are seconds to a few minutes.

How it maps onto this engine:

  predicted reuse -> the session's REMAINING time to return, re-evaluated at every eviction
                     from how long it has already been away. Three predictors:
                       cond   (the CacheWise proxy) the empirical distribution of the gaps seen
                              so far -- the session's own once it has >= 3, else everyone's --
                              conditioned on the elapsed wait: remaining = median of the
                              observed gaps longer than `elapsed`, minus `elapsed`; if none is
                              longer, twice the longest seen (already longer than anything
                              observed: unlikely soon). AgentX carries no tool names, so a
                              session's own history stands in for CacheWise's per-cluster
                              duration model.
                       ewma   per-session EWMA of past gaps (alpha 0.5, seeded 0.3 s). Kept for
                              the record: this was the first proxy and it is a worse predictor
                              (see the 2026-10-19 note below).
                       known  the true duration of the current step (engine `oracle_stalls`):
                              what a lab orchestrator that schedules the step can declare.
                              This is the "duration is known, not predicted" arm, the
                              headroom a timescale-aware retention policy has.
  overdue         -> a session whose predicted return has passed is NOT "needed now". The
                     first version keyed it on its stale prediction, which sorts it before
                     every session with a future prediction, so it was never evicted and the
                     policy evicted the sessions genuinely about to return instead (16 coding
                     sessions, 2026-10-19: 11.6 of 13 stalled sessions overdue at a typical
                     eviction; hit 0.76 vs LRU 0.955). `cond` has no overdue state by
                     construction; `ewma` and `known` take remaining = max(d, elapsed) once overdue.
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

import bisect
import collections

CODING_MEDIAN_GAP_S = 0.304     # calibration/tool_latency.yaml p50 per-round tool time
EWMA_ALPHA = 0.5
COND_MIN_SAMPLES = 3


class PredictedReuseDrop(LRULeafDrop):
    """Evict the block whose session is predicted to return furthest in the future."""

    def __init__(self, predictor: str = "cond", pool: int = 256, sim=None):
        super().__init__(sim)
        if predictor not in ("cond", "ewma", "known"):
            raise ValueError(predictor)
        self.gaps_all: list[float] = [CODING_MEDIAN_GAP_S]        # sorted, seeded like ewma
        self.gaps_s: dict = collections.defaultdict(list)       # sid -> sorted
        self._memo_t, self._memo = None, {}                      # per-select_victim key memo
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
        """Duration predicted at stall start (used for the error statistic, and as the
        horizon for ewma/known). `cond` re-evaluates at eviction time, see `_remaining`."""
        if self.predictor == "known":
            # None = the engine has no next arrival for this session (its last request):
            # the orchestrator knows the session is finished, so its KV is never needed.
            # The registry runs this arm with oracle_stalls=True (ORACLE_POLICIES).
            return float("inf") if expected is None else float(expected)
        if self.predictor == "cond":
            return self._remaining(sid, 0.0)
        return self.ewma.get(sid, CODING_MEDIAN_GAP_S)

    def _remaining(self, sid, elapsed: float) -> float:
        """Conditional remaining time: median of the observed gaps longer than `elapsed`,
        minus `elapsed`; twice the longest observed when none is longer."""
        src = self.gaps_s[sid] if len(self.gaps_s[sid]) >= COND_MIN_SAMPLES else self.gaps_all
        i = bisect.bisect_right(src, elapsed)
        n = len(src)
        if i >= n:
            return src[-1] * 2.0
        # median of src[i:] without copying the tail (the global list reaches 10^5 entries and
        # this runs per session per eviction; the slice made 393-session cells take an hour)
        return src[i + (n - i) // 2] - elapsed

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
        bisect.insort(self.gaps_all, actual)
        bisect.insort(self.gaps_s[session_id], actual)

    def _session_key(self, s, t: float) -> float:
        """When session `s` is next expected to need its KV, as of time t."""
        t0 = self.stall_start.get(s)
        if t0 is None:
            return t                            # not stalled: about to be used
        if self.predictor == "cond":
            return t + self._remaining(s, t - t0)
        v = self.predicted.get(s, t)
        if v <= t:
            # overdue: never "needed now". Away longer than predicted means at least
            # as long again is the better bet, so remaining = max(prediction, elapsed).
            v = t + max(self.pred_dur.get(s, 0.0), t - t0)
        return v

    def _key(self, cache, b, t: float) -> float:
        nd = cache.node[b]
        if not nd.sess:
            return nd.last                      # orphan: LRU order
        memo = self._memo if self._memo_t == t else None
        best = None
        for s in nd.sess:
            if memo is not None and s in memo:
                v = memo[s]
            else:
                v = self._session_key(s, t)
                if memo is not None:
                    memo[s] = v
            if best is None or v < best:
                best = v                        # a block is needed when its EARLIEST holder returns
        return best

    def select_victim(self, cache, tier: str, t: float):
        self.victim_calls += 1
        # one key per session per call: the 256-block pool holds blocks of few sessions, and
        # `cond`'s bisect per block made 393-session cells take hours (2026-10-19). Decisions
        # are identical; the memo is only valid within this call (state changes between calls).
        self._memo_t, self._memo = t, {}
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
