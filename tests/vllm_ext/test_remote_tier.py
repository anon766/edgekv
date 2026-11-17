"""edgekv.vllm_ext.remote_tier against the real vLLM 0.33 tier plumbing, with an in-process
edgekv.kvserver standing in for the remote host. No GPU, no spec: the tier is built directly on
a bytearray that plays the CPU staging buffer (one 4 KiB "chunk" per slot).

    srun -A gts-ag117 -q embers -p cpu-small -c 2 --mem=16G -t 20 \
        env EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src $VLLM_ENV/bin/python -B -m pytest tests/vllm_ext/test_remote_tier.py -q
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

vllm = pytest.importorskip("vllm")
from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import TransferJob

from edgekv.kvserver import KVServer
from edgekv.vllm_ext.remote_tier import RemoteKVTier

CHUNK = 4096
N_SLOTS = 8


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _key(i: int):
    return make_offload_key(f"chunk-{i:04d}".encode().ljust(32, b"\0")[:32], 0)


def _ctx(req_id="r0"):
    return ReqContext(req_id=req_id, kv_transfer_params=None)


def _job(job_id, keys, slots, promotion):
    return TransferJob(job_id=job_id, keys=list(keys), chunk_ids=np.array(slots, dtype=np.int64), is_promotion=promotion, req_context=_ctx())


@pytest.fixture
def server(tmp_path):
    try:
        srv = KVServer("127.0.0.1", 0, capacity_bytes=64 * CHUNK, stats_path=str(tmp_path / "kvserver_stats.json"), stats_every_s=1000)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost server")
    srv.serve_in_thread()
    yield srv
    srv.stop()


@pytest.fixture
def tier_factory(tmp_path):
    made = []

    def make(port, link="lan_10g", **kw):
        buf = bytearray(N_SLOTS * CHUNK)
        view = memoryview(buf).cast("B", shape=[N_SLOTS, CHUNK])     # strides[0] == CHUNK, like the primary tier's view
        t = RemoteKVTier(offloading_spec=None, primary_kv_view=view, tier_type="RemoteKVTier", host="127.0.0.1", port=port,
                         link_profile=link, counters_path=str(tmp_path / "link_counters.json"), n_read_threads=2, n_write_threads=2,
                         connect_timeout_s=0.5, io_timeout_s=5.0, **kw)
        clock = FakeClock()
        if t.sched is not None:
            t.sched.set_clock(clock)
        made.append(t)
        return t, buf, clock
    yield make
    for t in made:
        t.shutdown()


def resolve(tier, key, ctx, timeout=2.0):
    """Step like the engine: lookup, flush at on_schedule_end, lookup again, until the async HAS
    resolves (vLLM's AsyncLookupManager drains worker results only on the first lookup after a flush)."""
    r = tier.lookup(key, ctx)
    deadline = time.time() + timeout
    while r is LookupResult.RETRY and time.time() < deadline:
        tier.on_schedule_end(None)
        time.sleep(0.01)
        r = tier.lookup(key, ctx)
    return r


def finished(tier, timeout=5.0):
    """Poll get_finished_jobs until the pool reports the transfer (the link may still hold it)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = list(tier.get_finished_jobs())
        if out or tier._held:
            return out
        time.sleep(0.01)
    return list(tier.get_finished_jobs())


def test_store_then_lookup_then_load_round_trips_the_bytes_over_tcp(server, tier_factory):
    tier, buf, clock = tier_factory(server.port)
    keys = [_key(i) for i in range(3)]
    payload = [os.urandom(CHUNK) for _ in keys]
    for i, p in enumerate(payload):
        buf[i * CHUNK:(i + 1) * CHUNK] = p
    tier.submit_store(_job(1, keys, [0, 1, 2], promotion=False))
    assert tier.lookup(keys[0], _ctx()) is LookupResult.RETRY       # on the link
    tier.drain_jobs()
    assert finished(tier) == [] and 1 in tier._held                  # bytes arrived; the 10 GbE link has not "delivered"
    assert server.store.snapshot()["n_keys"] == 3                    # ... but the remote really holds them
    clock.t += 5.0
    out = list(tier.get_finished_jobs())
    assert [r.job_id for r in out] == [1] and out[0].success and out[0].transfer_bytes == 3 * CHUNK
    assert tier.completed_bytes["up"] == 3 * CHUNK and tier.backlog_s("up") == 0.0
    # lookup: async HAS on the lookup thread -> RETRY, flush, then HIT; an unknown key is a MISS
    ctx = _ctx("r1")
    assert tier.lookup(keys[1], ctx) is LookupResult.RETRY
    assert resolve(tier, keys[1], ctx) is LookupResult.HIT
    assert resolve(tier, _key(99), ctx) is LookupResult.MISS
    # load into fresh slots: bytes identical, no intermediate copy needed
    for s in (5, 6, 7):
        buf[s * CHUNK:(s + 1) * CHUNK] = bytes(CHUNK)
    tier.submit_load(_job(2, keys, [5, 6, 7], promotion=True))
    tier.drain_jobs()
    finished(tier)
    clock.t += 5.0
    out = list(tier.get_finished_jobs())
    assert [r.job_id for r in out] == [2] and out[0].success
    assert [bytes(buf[s * CHUNK:(s + 1) * CHUNK]) for s in (5, 6, 7)] == payload
    c = tier.counters()
    assert c["released"] == {"up": 1, "down": 1} and c["server"]["hits"] == 3 and c["failed_jobs"] == {"up": 0, "down": 0}
    assert tier.transfer_s["down"] > 0 and tier.transfer_s["up"] > 0   # the real transfers took wall time
    tier.write_counters()
    assert tier.counters_path.exists()


def test_unshaped_tier_reports_as_soon_as_the_transfer_lands(server, tier_factory):
    tier, buf, _ = tier_factory(server.port, link=None)
    assert tier.sched is None and tier.backlog_s("up") == 0.0
    tier.submit_store(_job(1, [_key(1)], [0], promotion=False))
    tier.drain_jobs()
    out = finished(tier)
    assert [r.job_id for r in out] == [1] and out[0].success and not tier._held


def test_missing_chunk_on_load_keeps_the_ones_before_it(server, tier_factory):
    tier, buf, clock = tier_factory(server.port)
    keys = [_key(i) for i in range(3)]
    tier.submit_store(_job(1, keys[:2], [0, 1], promotion=False))   # keys[2] never stored
    tier.drain_jobs(); finished(tier); clock.t += 5.0; list(tier.get_finished_jobs())
    tier.submit_load(_job(2, keys, [4, 5, 6], promotion=True))
    tier.drain_jobs(); finished(tier); clock.t += 5.0
    out = list(tier.get_finished_jobs())
    assert len(out) == 1 and not out[0].success
    assert tuple(out[0].successful_keys) == tuple(keys[:2])          # the two that landed are kept
    assert tier.failed_jobs["down"] == 1 and tier.consecutive_failures == 1
    # the miss is remembered for the lookup cache: no RETRY storm on a key the server lacks
    assert resolve(tier, keys[2], _ctx("r9")) is LookupResult.MISS


def test_server_down_fails_jobs_and_opens_the_breaker(server, tier_factory):
    tier, buf, clock = tier_factory(server.port, break_after=2)
    server.stop()                                                     # the remote host is gone
    for j in (1, 2):
        tier.submit_store(_job(j, [_key(j)], [j], promotion=False))
        tier.drain_jobs(); finished(tier); clock.t += 5.0
        list(tier.get_finished_jobs())
    assert tier.failed_jobs["up"] == 2 and tier.broken
    assert resolve(tier, _key(1), _ctx("rz")) is LookupResult.MISS and tier.lookup_failures >= 1
    assert tier.counters()["server"] is None
