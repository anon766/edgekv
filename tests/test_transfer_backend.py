import asyncio

import pytest

from edgekv.transfer_backend import (
    KVTransferBackend,
    SimulatedLinkBackend,
    TransferFailure,
    TransferNotFoundError,
)


def test_simulated_backend_round_trip_and_callbacks():
    async def run():
        backend = SimulatedLinkBackend(
            uplink_bandwidth_bytes_s=1_000_000,
            downlink_bandwidth_bytes_s=1_000_000,
        )
        completed = []
        receipt = await backend.upload(
            "prefix",
            b"cached kv",
            completion_callback=completed.append,
        )

        assert isinstance(backend, KVTransferBackend)
        assert await backend.exists("prefix")
        assert await backend.fetch("prefix") == b"cached kv"
        assert receipt.direction == "upload"
        assert receipt.size_bytes == len(b"cached kv")
        assert [item.direction for item in completed] == ["upload"]

    asyncio.run(run())


def test_simulated_link_uses_independent_uplink_and_downlink_queues():
    async def run():
        backend = SimulatedLinkBackend(
            uplink_bandwidth_bytes_s=100,
            downlink_bandwidth_bytes_s=100,
            uplink_latency_s=0.001,
            downlink_latency_s=0.01,
        )
        await backend.upload("seed", b"x")

        upload_task = asyncio.create_task(backend.upload("large", b"x" * 20))
        fetch_task = asyncio.create_task(backend.fetch("seed"))
        await asyncio.sleep(0.002)
        q_up = backend.Q_up
        q_down = backend.Q_down

        assert q_up > q_down > 0
        assert backend.q_up_s > 0
        assert backend.q_down_s > 0
        assert await fetch_task == b"x"
        await upload_task

    asyncio.run(run())


def test_simulated_backend_reports_injected_upload_failure():
    async def run():
        failures = []

        def fail_upload(direction, key):
            if direction == "upload":
                return OSError("simulated link failure")
            return None

        backend = SimulatedLinkBackend(
            uplink_bandwidth_bytes_s=1_000_000,
            downlink_bandwidth_bytes_s=1_000_000,
            failure_injector=fail_upload,
        )
        with pytest.raises(TransferFailure) as error:
            await backend.upload("prefix", b"data", failure_callback=failures.append)

        assert error.value.direction == "upload"
        assert isinstance(error.value.cause, OSError)
        assert failures == [error.value]
        assert not await backend.exists("prefix")

    asyncio.run(run())


def test_simulated_backend_reports_missing_fetch():
    async def run():
        failures = []
        backend = SimulatedLinkBackend(
            uplink_bandwidth_bytes_s=1,
            downlink_bandwidth_bytes_s=1,
        )

        with pytest.raises(TransferFailure) as error:
            await backend.fetch("missing", failure_callback=failures.append)

        assert error.value.direction == "fetch"
        assert isinstance(error.value.cause, TransferNotFoundError)
        assert failures == [error.value]

    asyncio.run(run())


def test_simulated_backend_supports_async_completion_callbacks():
    async def run():
        completed = asyncio.Event()
        backend = SimulatedLinkBackend(
            uplink_bandwidth_bytes_s=1_000_000,
            downlink_bandwidth_bytes_s=1_000_000,
        )

        async def on_complete(receipt):
            assert receipt.key == "async"
            completed.set()

        await backend.upload("async", b"x", completion_callback=on_complete)
        assert completed.is_set()

    asyncio.run(run())
