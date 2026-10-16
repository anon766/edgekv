"""GPU occupancy as a post-pass over the Engine's per-request records (T4, 2026-10-16).

The Engine prices every request alone at its arrival time: TTFT = transfer + recompute +
write-back wait, against a GPU that is never busy. A *throughput* number needs the GPU to
be a shared resource. The cache state a request meets depends only on what arrived before
it, never on how long an earlier request then waited for the GPU, so each request's GPU
service time is known from its `per_request` record and the queue can be simulated after
the run. Past the knee the queue grows faster than the load; that knee is the peak
sustainable load.

Service time per request (prefill only):

    service = recompute_s                        prefill of the missed tokens (calibrated fit)
            + floor_s + b_per_token * cached     measured TTFT context term (calibration
                                                 `ttft_server`): attending over the cached
                                                 prefix is not free

Arrivals are CLOSED LOOP PER SESSION: a session's next request is issued at
`done(previous) + tool gap`, where the tool gap is the trace's `t_i - (t_{i-1} + api_{i-1})`
and `done = start + max(service, api)` (the answer takes at least as long as it did in the
trace, which covers the decode we do not model). Without this, a session whose modelled
prefill is longer than the trace's recorded LLM latency queues behind *itself* at 2 % GPU
utilisation (measured 2026-10-16: p95 32 s at 30 coding sessions), which is an artefact of
replaying arrival times through a slower server, not load. Arrivals are never moved
earlier than the trace. The cache state is still the Engine's, evaluated at trace time;
the shift is seconds against a two-hour arrival window and is reported (`span_stretch`).

Not modelled, stated wherever the numbers appear: decode as GPU work, batching
(`max_num_seqs`, chunked prefill), and cross-session closed-loop effects on the cache.
`sjf` orders the waiting set by service time (CacheWise's prefix-aware shortest-job-first)
for an ablation; `fifo` is the default and what vLLM's FCFS scheduler does.
"""
from __future__ import annotations

import heapq
import math
import statistics
from collections import defaultdict


def context_fit(calib: dict, device: str = "server_gpu") -> tuple[float, float]:
    """(floor_s, b_per_token) of the measured TTFT-vs-cached-context line."""
    fit = ((calib.get("ttft_server") or {}).get(device) or {}).get("fit_linear")
    if not fit:
        raise KeyError(f"calibration has no ttft_server.{device}.fit_linear; run ttft_floor_probe")
    return float(fit["floor_s"]), float(fit["b_per_token"])


def service_seconds(req: dict, tok_per_block: int, floor_s: float, b_per_token: float) -> float:
    return float(req["recompute_s"]) + floor_s + b_per_token * req["hit_blocks"] * tok_per_block


def fifo(arrivals: list[float], service: list[float]) -> list[float]:
    """Start times on one GPU served in arrival order (open loop; used in tests and as
    the reference the closed-loop schedule reduces to when nothing is late)."""
    free = 0.0
    starts = []
    for t, s in zip(arrivals, service):
        st = t if t > free else free
        starts.append(st)
        free = st + s
    return starts


def sjf(arrivals: list[float], service: list[float]) -> list[float]:
    """Start times when the GPU picks the shortest waiting request each time it frees.
    Non-preemptive; ties broken by arrival order. Arrivals must be sorted. Open loop."""
    n = len(arrivals)
    starts = [0.0] * n
    heap: list = []
    i, free = 0, 0.0
    while i < n or heap:
        if not heap:
            free = max(free, arrivals[i])
        while i < n and arrivals[i] <= free:
            heapq.heappush(heap, (service[i], i))
            i += 1
        s, j = heapq.heappop(heap)
        starts[j] = free
        free += s
    return starts


def closed_loop(per_request: list[dict], service: list[float], sched: str = "fifo"):
    """Per-session closed-loop arrivals through one GPU.

    Returns (arrivals, starts, dones). Request i of a session arrives at
    max(trace t_i, done_{i-1} + gap_i); gap_i = t_i - (t_{i-1} + api_{i-1}) clamped at 0.
    `sched` is "fifo" (serve in arrival order) or "sjf" (shortest service first among the
    waiting). Non-preemptive.
    """
    n = len(per_request)
    arrivals = [0.0] * n
    starts = [0.0] * n
    dones = [0.0] * n
    by_session: dict = defaultdict(list)
    for i, r in enumerate(per_request):
        by_session[r["session"]].append(i)
    nxt = {}            # request index -> index of the session's next request
    for idxs in by_session.values():
        for a, b in zip(idxs, idxs[1:]):
            nxt[a] = b
    pending: list = []  # (arrival, seq, idx) -- future arrivals
    seq = 0
    for idxs in by_session.values():
        i = idxs[0]
        arrivals[i] = float(per_request[i]["t"])
        heapq.heappush(pending, (arrivals[i], seq, i)); seq += 1
    waiting: list = []  # key -> (key, seq, idx)
    free = 0.0

    def key(i):
        return (service[i], arrivals[i]) if sched == "sjf" else (arrivals[i],)

    while pending or waiting:
        if not waiting:
            t, _, i = heapq.heappop(pending)
            free = max(free, t)
            heapq.heappush(waiting, (key(i), seq, i)); seq += 1
        while pending and pending[0][0] <= free:
            t, _, i = heapq.heappop(pending)
            heapq.heappush(waiting, (key(i), seq, i)); seq += 1
        _, _, i = heapq.heappop(waiting)
        starts[i] = free
        free += service[i]
        r = per_request[i]
        dones[i] = starts[i] + max(service[i], float(r.get("api", 0.0)))
        j = nxt.get(i)
        if j is not None:
            # shift the session's next request by how late this answer finished relative to
            # the trace (0 when our service fits inside the recorded latency)
            late = max(0.0, dones[i] - (float(r["t"]) + float(r.get("api", 0.0))))
            arrivals[j] = float(per_request[j]["t"]) + late
            heapq.heappush(pending, (arrivals[j], seq, j)); seq += 1
    return arrivals, starts, dones


SCHEDULERS = ("fifo", "sjf")


def _pct(sorted_vals: list[float], q: float) -> float:
    # same nearest-rank convention as RunResult.summary
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))] if sorted_vals else 0.0


_ZERO = {"gpu_busy_s": 0.0, "gpu_util": 0.0, "offered_req_s": 0.0, "achieved_req_s": 0.0,
         "capacity_req_s": 0.0, "gpu_service_mean_s": 0.0, "span_stretch": 1.0,
         "ttft_q_p50": 0.0, "ttft_q_p95": 0.0, "ttft_q_p99": 0.0, "ttft_q_mean": 0.0,
         "queue_wait_mean_s": 0.0, "queue_wait_p95_s": 0.0, "queue_wait_max_s": 0.0,
         "queued_frac": 0.0, "late_frac": 0.0}


def summarize(per_request: list[dict], span_s: float, tok_per_block: int,
              floor_s: float, b_per_token: float, sched: str = "fifo") -> dict:
    """Queue the per-request records through one GPU and report throughput quantities.

    `ttft_q` = queue wait + transfer + write-back wait + service (the Engine's TTFT plus the
    wait and the context term). `offered_req_s` is the trace's arrival rate;
    `achieved_req_s` is requests over the closed-loop span (what the GPU actually got
    through); `capacity_req_s` is the rate at which this policy's service demand would keep
    the GPU 100 % busy. `late_frac` is the share of requests whose arrival was pushed later
    than the trace by their own session's previous request.
    """
    if sched not in SCHEDULERS:
        raise ValueError(f"sched must be one of {SCHEDULERS}")
    if not per_request:
        return {"gpu_sched": sched, **_ZERO}
    service = [service_seconds(r, tok_per_block, floor_s, b_per_token) for r in per_request]
    arrivals, starts, dones = closed_loop(per_request, service, sched)
    waits = [st - t for st, t in zip(starts, arrivals)]
    ttft_q = [w + float(r["transfer_s"]) + float(r["evict_wait_s"]) + s
              for w, r, s in zip(waits, per_request, service)]
    busy = sum(service)
    n = len(per_request)
    span_q = max(dones) - min(arrivals)
    tq, wq = sorted(ttft_q), sorted(waits)
    return {
        "gpu_sched": sched,
        "gpu_busy_s": busy,
        "gpu_util": busy / span_q if span_q > 0 else math.inf,
        "offered_req_s": n / span_s if span_s > 0 else math.inf,
        "achieved_req_s": n / span_q if span_q > 0 else math.inf,
        "capacity_req_s": n / busy if busy > 0 else math.inf,
        "gpu_service_mean_s": busy / n,
        "span_stretch": span_q / span_s if span_s > 0 else math.inf,
        "ttft_q_p50": _pct(tq, 0.50),
        "ttft_q_p95": _pct(tq, 0.95),
        "ttft_q_p99": _pct(tq, 0.99),
        "ttft_q_mean": statistics.fmean(ttft_q),
        "queue_wait_mean_s": statistics.fmean(waits),
        "queue_wait_p95_s": _pct(wq, 0.95),
        "queue_wait_max_s": wq[-1],
        "queued_frac": sum(1 for w in waits if w > 0) / n,
        "late_frac": sum(1 for a, r in zip(arrivals, per_request) if a > float(r["t"])) / n,
    }


def peak_sustainable(points: list[tuple[float, float]], slo_s: float) -> dict:
    """Peak sustainable load from a load sweep.

    `points` are (achieved_req_s, ttft_q_p95) at increasing load. The peak is the largest
    load whose p95 meets the SLO, log-log interpolated between the last passing and the
    first failing point. If no point fails the knee was not reached: `reached` is False and
    `peak_req_s` is the largest passing load (a lower bound). If the first point already
    fails, `peak_req_s` is None and `upper_req_s` is that load.
    """
    pts = sorted(points)
    passing = [(l, p) for l, p in pts if p <= slo_s]
    failing = [(l, p) for l, p in pts if p > slo_s]
    if not passing:
        return {"peak_req_s": None, "reached": True, "upper_req_s": pts[0][0] if pts else None,
                "n_points": len(pts)}
    l1, p1 = passing[-1]
    later_fail = [(l, p) for l, p in failing if l > l1]
    if not later_fail:
        return {"peak_req_s": l1, "reached": False, "upper_req_s": None, "n_points": len(pts)}
    l2, p2 = later_fail[0]
    if p1 <= 0 or p2 <= p1:
        peak = l1
    else:
        f = (math.log(slo_s) - math.log(p1)) / (math.log(p2) - math.log(p1))
        peak = math.exp(math.log(l1) + f * (math.log(l2) - math.log(l1)))
    return {"peak_req_s": peak, "reached": True, "upper_req_s": l2, "n_points": len(pts),
            "last_pass_req_s": l1, "first_fail_req_s": l2}
