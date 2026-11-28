"""Request-level metrics shared by E6 reports."""
from statistics import mean, median


def request_metrics(rows, wall):
    ok = [r for r in rows if r["status"] == "ok"]
    timed = [r["first_token_ms"] for r in ok if r.get("first_token_ms") is not None]
    passed = sum(ms <= 1000 for ms in timed)
    reusable_s = [
        r["first_token_ms"] / 1000 for r in ok
        if (r.get("round_idx") or 0) > 0 and (r.get("expected_prefix_tokens") or 0) > 0
        and r.get("first_token_ms") is not None
    ]
    reusable_total = sum(1 for r in rows if (r.get("round_idx") or 0) > 0
                         and (r.get("expected_prefix_tokens") or 0) > 0)
    reusable_met = sum(seconds <= 1 for seconds in reusable_s)
    missed = [max(0, r["expected_prefix_tokens"] - r["server_cached_prompt_tokens"])
              for r in ok if r.get("expected_prefix_tokens") is not None
              and r.get("server_cached_prompt_tokens") is not None]
    uncached = [r["server_uncached_prompt_tokens"] for r in ok
                if r.get("server_uncached_prompt_tokens") is not None]
    return dict(
                successes_missing_ttft=len(ok)-len(timed), met_1s=passed,
                goodput_1s_req_s=passed/wall if wall and len(timed)==len(ok) else None,
                reusable_returns_total=reusable_total, reusable_met_1s=reusable_met,
                reusable_goodput_1s_per_min=60 * reusable_met / wall if wall else None,
                reusable_met_1s_pct=100 * reusable_met / reusable_total if reusable_total else None,
                reusable_returns_timed=len(reusable_s),
                reusable_ttft_p50_s=median(reusable_s) if reusable_s else None,
                reusable_ttft_mean_s=mean(reusable_s) if reusable_s else None,
                cache_counts_observed=len(missed),
                estimated_recomputed_prefix_tok_s=sum(missed)/wall if wall and len(missed)==len(ok) else None,
                uncached_prompt_tok_s=sum(uncached)/wall if wall and len(uncached)==len(ok) else None,
                gpu_busy_s=None, capacity_req_per_gpu_busy_s=None)
