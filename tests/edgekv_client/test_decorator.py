import asyncio
import inspect
import math
import threading

import pytest
from edgekv_client.events import RecordingEventSink

from edgekv_client import (
    EdgeKVClient,
    EdgeKVConfig,
    copy_context_callable,
    edgekv_request_args,
    edgekv_session,
    edgekv_tool,
)


def test_sync_tool_preserves_result_signature_and_emits_start_end():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=12.0)
    def add(value: int, increment: int = 1) -> int:
        """Add two values."""
        return value + increment

    with edgekv_session("s-1", sink):
        assert add(2, increment=3) == 5

    assert str(inspect.signature(add)) == "(value: int, increment: int = 1) -> int"
    assert add.__doc__ == "Add two values."
    assert [event["type"] for event in sink.events] == ["tool_start", "tool_end"]
    assert sink.events[0]["duration_s"] == 12.0
    assert sink.events[1]["status"] == "ok"


def test_callable_duration_is_clamped_and_only_scalar_metadata_is_emitted():
    sink = RecordingEventSink()

    @edgekv_tool(
        duration_s=lambda url, **kwargs: 30.0 if "cache" in url else 2.0,
        max_duration_s=10.0,
    )
    def fetch(url: str, **kwargs) -> str:
        return "done"

    with edgekv_session("s-2", sink):
        assert fetch("cache://private", api_key="secret") == "done"
        args = edgekv_request_args()

    assert sink.events[0]["duration_s"] == 10.0
    assert all(
        isinstance(value, (str, int, float, bool)) or value is None
        for event in sink.events
        for value in event.values()
    )
    assert "secret" not in repr(sink.events)
    assert set(args) == {"vllm_xargs"}
    assert set(args["vllm_xargs"]) == {
        "edgekv_session_id",
        "edgekv_turn",
        "edgekv_prev_tools",
        "edgekv_prev_declared_s",
        "edgekv_prev_actual_s",
    }


def test_tool_exception_passes_through_and_emits_error_end():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=1)
    def fail():
        raise LookupError("tool failed")

    with edgekv_session("s", sink), pytest.raises(LookupError, match="tool failed"):
        fail()

    assert sink.events[-1]["status"] == "error"


def test_async_tool_cancellation_emits_cancelled_end():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=1)
    async def wait_forever():
        await asyncio.Event().wait()

    async def run():
        with edgekv_session("s", sink):
            task = asyncio.create_task(wait_forever())
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert sink.events[-1]["status"] == "cancelled"


def test_parallel_tools_report_each_call_and_aggregate_wait():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=lambda delay: delay)
    async def tool(delay: float):
        await asyncio.sleep(delay)

    async def run():
        with edgekv_session("parallel", sink):
            await asyncio.gather(tool(0.02), tool(0.01), tool(0.005))
            return edgekv_request_args()

    args = asyncio.run(run())["vllm_xargs"]
    assert len([event for event in sink.events if event["type"] == "tool_start"]) == 3
    assert len([event for event in sink.events if event["type"] == "tool_end"]) == 3
    assert args["edgekv_prev_tools"] == 3
    assert args["edgekv_prev_declared_s"] == 0.02
    assert args["edgekv_prev_actual_s"] > 0
    assert args["edgekv_turn"] == 0


def test_turn_increments_and_metadata_resets_after_each_request():
    with edgekv_session("s"):
        first = edgekv_request_args()["vllm_xargs"]
        second = edgekv_request_args()["vllm_xargs"]

    assert first["edgekv_turn"] == 0
    assert second["edgekv_turn"] == 1
    assert second["edgekv_prev_tools"] == 0
    assert second["edgekv_prev_actual_s"] == -1.0


def test_no_session_and_disabled_ablation_do_not_emit_events():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=5)
    def identity(value):
        return value

    assert identity(3) == 3
    with edgekv_session("s", sink, config=EdgeKVConfig(enabled=False)):
        assert identity(4) == 4
        assert edgekv_request_args() == {}
    assert sink.events == []


def test_client_object_provides_config_and_recording_sink():
    sink = RecordingEventSink()
    client = EdgeKVClient(
        base_url="http://localhost:8000",
        sink=sink,
        config=EdgeKVConfig(max_duration_s=3),
    )

    @edgekv_tool(duration_s=5)
    def work():
        return "ok"

    with edgekv_session("client", client):
        assert work() == "ok"

    assert sink.events[0]["duration_s"] == 3


def test_contextvars_copy_helper_propagates_session_to_threads():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=2)
    def work():
        return "worked"

    with edgekv_session("threaded", sink):
        thread = threading.Thread(target=copy_context_callable(work))
        thread.start()
        thread.join()

    assert [event["type"] for event in sink.events] == ["tool_start", "tool_end"]


def test_asyncio_to_thread_inherits_the_current_session():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=2)
    def work():
        return "thread result"

    async def run():
        with edgekv_session("async-thread", sink):
            return await asyncio.to_thread(work)

    assert asyncio.run(run()) == "thread result"
    assert [event["type"] for event in sink.events] == ["tool_start", "tool_end"]


def test_learned_duration_ema_is_used_when_declaration_is_missing():
    sink = RecordingEventSink()
    client = EdgeKVClient(
        sink=sink,
        config=EdgeKVConfig(learned_duration_alpha=1.0),
    )

    @edgekv_tool()
    def no_declaration():
        return None

    with edgekv_session("s1", client):
        no_declaration()
    with edgekv_session("s2", client):
        no_declaration()
    with edgekv_session("s3", client):
        no_declaration()

    assert sink.events[0]["duration_s"] is None
    assert sink.events[2]["duration_source"] == "learned"
    assert isinstance(sink.events[2]["duration_s"], float)
    assert sink.events[4]["duration_source"] == "learned"
    assert sink.events[4]["duration_s"] > 0


def test_learned_duration_ema_converges():
    client = EdgeKVClient(
        config=EdgeKVConfig(learned_duration_alpha=0.5),
    )
    key = ("tool", "bucket")
    client.observe_duration(key, 2.0)
    client.observe_duration(key, 4.0)

    assert client.learned_duration(key) == 3.0


def test_declared_duration_takes_precedence_over_learned_estimate():
    sink = RecordingEventSink()
    client = EdgeKVClient(sink=sink)
    client.observe_duration(("query", ""), 9.0)

    @edgekv_tool(duration_s=2.0, name="query")
    def query():
        return "result"

    with edgekv_session("s", client):
        query()

    assert sink.events[0]["duration_s"] == 2.0
    assert sink.events[0]["duration_source"] == "declared"


@pytest.mark.parametrize("duration", [-1.0, math.nan, math.inf, True])
def test_invalid_duration_is_logged_as_undeclared_without_breaking_tool(duration):
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=duration)
    def work():
        return "finished"

    with edgekv_session("invalid", sink):
        assert work() == "finished"

    assert sink.events[0]["duration_s"] is None
    assert sink.events[0]["duration_source"] == "invalid"


def test_emit_events_false_is_a_zero_network_ablation():
    sink = RecordingEventSink()

    @edgekv_tool(duration_s=1, emit_events=False)
    def work():
        return "ok"

    with edgekv_session("ablation", sink):
        assert work() == "ok"
        args = edgekv_request_args()

    assert sink.events == []
    assert args["vllm_xargs"]["edgekv_session_id"] == "ablation"


def test_method_and_staticmethod_wrapping_preserve_calls():
    sink = RecordingEventSink()

    class Tools:
        @edgekv_tool(duration_s=1)
        def instance(self, value):
            return value

        @staticmethod
        @edgekv_tool(duration_s=1)
        def static(value):
            return value

    tools = Tools()
    with edgekv_session("methods", sink):
        assert tools.instance(3) == 3
        assert tools.static(4) == 4

    assert len(sink.events) == 4


def test_sink_failure_does_not_change_tool_result_or_exception():
    class FailingSink:
        def emit(self, event):
            raise RuntimeError("event service down")

    @edgekv_tool(duration_s=1)
    def work():
        return "ok"

    with edgekv_session("sink-failure", FailingSink()):
        assert work() == "ok"
