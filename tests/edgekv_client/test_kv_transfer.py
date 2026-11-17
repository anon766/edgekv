"""The decorator -> EdgeKV plugin bridge (edgekv_client.kv_transfer), without vLLM."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from edgekv_client.events import RecordingEventSink

from edgekv_client import (
    DeclarationSink,
    EdgeKVConfig,
    edgekv_kv_transfer_params,
    edgekv_session,
    edgekv_tool,
)

CONTRACT = {"session_id", "ordinal", "declared_duration_s", "final", "launch_wave", "n_tokens"}


def test_params_follow_the_plugin_contract_and_consume_ordinals():
    with edgekv_session("s-kv", RecordingEventSink(), config=EdgeKVConfig(default_wait_s=0.0)):
        a = edgekv_kv_transfer_params(n_tokens=1234)["kv_transfer_params"]
        b = edgekv_kv_transfer_params(300.0, launch_wave=0)["kv_transfer_params"]
        c = edgekv_kv_transfer_params(final=True)["kv_transfer_params"]
    assert CONTRACT <= set(a)
    assert (a["session_id"], a["ordinal"], a["declared_duration_s"], a["final"], a["n_tokens"]) == ("s-kv", 0, 0.0, False, 1234)
    assert a["declaration_source"] == "default"
    assert (b["ordinal"], b["declared_duration_s"], b["launch_wave"], b["declaration_source"]) == (1, 300.0, 0, "declared")
    assert (c["ordinal"], c["declared_duration_s"], c["final"], c["declaration_source"]) == (2, None, True, "final")
    assert all(isinstance(v, (str, int, float, bool)) or v is None for v in a.values())
    assert edgekv_kv_transfer_params() == {}                       # no session: nothing to attach


def test_request_time_declaration_falls_back_to_the_learned_wait():
    @edgekv_tool(duration_s=5.0)
    def tool():
        time.sleep(0.02)

    with edgekv_session("s-ema", RecordingEventSink(), config=EdgeKVConfig(default_wait_s=7.0)) as st:
        first = edgekv_kv_transfer_params()["kv_transfer_params"]
        tool()
        second = edgekv_kv_transfer_params()["kv_transfer_params"]
        tool()
        assert st.wait_ema_s is not None and 0.01 < st.wait_ema_s < 1.0
    assert (first["declared_duration_s"], first["declaration_source"]) == (7.0, "default")
    assert second["declaration_source"] == "learned" and 0.01 < second["declared_duration_s"] < 1.0


def test_declaration_sink_posts_a_control_completion_at_tool_start_and_forwards_events():
    received = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                received.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"text":""}]}')

        def log_message(self, format, *args):
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost test server")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    inner = RecordingEventSink()
    sink = DeclarationSink(f"http://127.0.0.1:{server.server_port}", "qwen", inner=inner, timeout_s=1.0)

    @edgekv_tool(duration_s=240.0, name="run_hplc")
    def run_hplc():
        return "chromatogram"

    try:
        with edgekv_session("s-decl", sink):
            edgekv_kv_transfer_params()            # the LLM request that precedes the tool call: ordinal 0
            assert run_hplc() == "chromatogram"
        sink._queue.join()
        assert [e["type"] for e in inner.events] == ["tool_start", "tool_end"]
        assert len(received) == 1 and received[0][0] == "/v1/completions"
        body = received[0][1]
        assert body["model"] == "qwen" and body["max_tokens"] == 1
        p = body["kv_transfer_params"]
        assert p["declare"] is True and p["session_id"] == "s-decl" and p["declared_duration_s"] == 240.0
        assert p["ordinal"] == 0 and p["tool_call_id"] == inner.events[0]["tool_call_id"]
        assert sink.sent == 1 and sink.failures == 0
    finally:
        sink.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def test_declaration_sink_never_blocks_the_tool_when_the_engine_is_unreachable():
    sink = DeclarationSink("http://127.0.0.1:1", "qwen", timeout_s=0.05, retries=0)

    @edgekv_tool(duration_s=1.0)
    def tool():
        return "still works"

    try:
        t0 = time.perf_counter()
        with edgekv_session("s-down", sink):
            assert tool() == "still works"
        assert time.perf_counter() - t0 < 0.5
        sink._queue.join()
        assert sink.failures == 1 and sink.sent == 0
    finally:
        sink.close(timeout_s=0.5)
