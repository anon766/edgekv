"""Milestone-0 gate: does this vLLM expose every hook edgekv.vllm_ext builds on?

    $VLLM_ENV/bin/python -m edgekv.vllm_ext.apicheck        # exit 0 = OK, prints the version

Run in the vllm env on a compute node (vllm imports torch). Asserts names, the 0.33 hook
signatures and the monkeypatch point spec.py relies on; a failure here means the plugin must
not be started against that vLLM (API drift), see docs/04-experiment-log.md.
"""
from __future__ import annotations

import inspect
import sys


def check() -> list[str]:
    problems: list[str] = []
    import vllm

    from edgekv.vllm_ext import VLLM_MIN

    if not vllm.__version__.startswith(VLLM_MIN):
        problems.append(f"vllm {vllm.__version__} is not {VLLM_MIN}.x")

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as sch
    from vllm.v1.kv_offload import base as kb
    from vllm.v1.kv_offload.cpu.policies import base as pb
    from vllm.v1.kv_offload.cpu.policies import factory as pf
    from vllm.v1.kv_offload.cpu.policies import lru as pl
    from vllm.v1.kv_offload.tiering import base as tb
    from vllm.v1.kv_offload.tiering import factory as tf
    from vllm.v1.kv_offload.tiering import manager as tm
    from vllm.v1.kv_offload.tiering import spec as ts
    from vllm.v1.kv_offload.tiering.fs import manager as fsm

    def has(mod, name):
        if not hasattr(mod, name):
            problems.append(f"{mod.__name__}.{name} missing")
            return None
        return getattr(mod, name)

    for name in ("OffloadingManager", "OffloadingSpec", "ReqContext", "LookupResult", "TierFilter",
                 "OffloadPolicy", "RequestOffloadingContext", "ScheduleEndContext", "OffloadKey"):
        has(kb, name)
    has(pb, "CachePolicy"); has(pb, "ChunkStatus")
    has(pl, "LRUCachePolicy")
    has(pf, "CachePolicyFactory")
    has(tb, "SecondaryTierManager"); has(tb, "TransferJob"); has(tb, "JobResult")
    has(tm, "TieringOffloadingManager"); has(tm, "CPUPrimaryTierOffloadingManager")
    has(ts, "TieringOffloadingSpec")
    has(tf, "SecondaryTierFactory")
    has(fsm, "FileSystemTierManager")

    # the patch point: spec.py swaps the module global while super().get_manager() runs
    if getattr(ts, "TieringOffloadingManager", None) is not getattr(tm, "TieringOffloadingManager", object()):
        problems.append("tiering.spec.TieringOffloadingManager is not the manager module's class (patch point moved)")

    def sig(cls, meth, expected):
        fn = getattr(cls, meth, None)
        if fn is None:
            problems.append(f"{cls.__name__}.{meth} missing")
            return
        params = [p for p in inspect.signature(fn).parameters if p != "self"]
        if params[:len(expected)] != list(expected):
            problems.append(f"{cls.__name__}.{meth}{tuple(params)} != {expected}")

    CP = pb.CachePolicy
    sig(CP, "insert", ("key", "chunk", "req_context"))
    sig(CP, "touch", ("keys", "req_context"))
    sig(CP, "on_request_access", ("keys", "req_context"))
    sig(CP, "on_request_finished", ("key_groups", "insertion_only_keys", "reused_keys", "req_context"))
    sig(CP, "evict", ("n", "protected"))
    OM = kb.OffloadingManager
    sig(OM, "lookup", ("key", "req_context"))
    sig(OM, "prepare_store", ("keys", "req_context"))
    sig(OM, "complete_store", ("keys", "req_context", "success"))
    sig(OM, "on_new_request", ("req_context",))
    sig(OM, "on_request_finished", ("req_context",))
    sig(OM, "on_schedule_end", ("context",))
    ST = tb.SecondaryTierManager
    sig(ST, "__init__", ("offloading_spec", "primary_kv_view", "tier_type", "backpressure_detector"))
    sig(ST, "submit_store", ("job_metadata",))
    sig(ST, "submit_load", ("job_metadata",))
    if not hasattr(ST, "tolerates_off_thread_polling"):
        problems.append("SecondaryTierManager.tolerates_off_thread_polling missing")
    TM = tm.TieringOffloadingManager
    for m in ("complete_store", "create_store_job", "on_schedule_end", "has_pending_work", "_register_job",
              "_next_job_id", "_process_finished_jobs", "lock"):
        if not hasattr(TM, m):
            problems.append(f"TieringOffloadingManager.{m} missing")
    sig(TM, "__init__", ("primary_tier", "secondary_tiers"))
    sig(TM, "create_store_job", ("keys", "req_context", "tier_idx"))
    if "kv_transfer_params" not in inspect.signature(kb.ReqContext).parameters:
        problems.append("ReqContext has no kv_transfer_params")
    if getattr(sch, "KV_LOAD_TIERS_KEY", None) != "kv_load_tiers":
        problems.append("kv_load_tiers key moved")
    return problems


def main() -> None:
    import vllm
    problems = check()
    print(f"vllm {vllm.__version__}: {'OK' if not problems else 'API DRIFT'}")
    for p in problems:
        print("  -", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
