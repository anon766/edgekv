import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from edgekv_client.events import HttpEventSink

from edgekv_client import EdgeKVClient, EdgeKVConfig, edgekv_session, edgekv_tool


def test_http_sink_posts_ordered_events_to_stub_and_tool_runs_after_start_ack():
    received = []
    received_lock = threading.Lock()
    start_acknowledged = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            event = json.loads(body)
            with received_lock:
                received.append((self.path, event))
            if self.path.endswith("tool_start"):
                start_acknowledged.set()
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost test server")
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    client = EdgeKVClient(
        base_url,
        config=EdgeKVConfig(event_timeout_s=0.5, retry_backoff_s=0),
    )

    @edgekv_tool(duration_s=1)
    def tool():
        assert start_acknowledged.is_set()
        return "result"

    try:
        with edgekv_session("http-test", client):
            assert tool() == "result"
        client.sink._queue.join()
        assert [path for path, _ in received] == [
            "/edgekv/tool_start",
            "/edgekv/tool_end",
        ]
        assert [event["type"] for _, event in received] == [
            "tool_start",
            "tool_end",
        ]
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=1)


def test_unreachable_http_endpoint_does_not_break_the_tool():
    client = EdgeKVClient(
        "http://127.0.0.1:1",
        config=EdgeKVConfig(
            event_timeout_s=0.01,
            event_retries=0,
            retry_backoff_s=0,
        ),
    )

    @edgekv_tool(duration_s=1)
    def tool():
        return "still works"

    try:
        with edgekv_session("unreachable", client):
            assert tool() == "still works"
    finally:
        client.close(timeout_s=0.5)


def test_http_sink_drops_events_when_bounded_queue_is_full():
    sink = HttpEventSink("http://localhost", queue_size=1, retries=0)
    entered_post = threading.Event()
    release_post = threading.Event()

    def blocked_post(event):
        entered_post.set()
        release_post.wait(timeout=1)
        return True

    sink._post = blocked_post
    event = {"type": "tool_end", "session_id": "s", "tool_call_id": "t"}
    sink.emit(event)
    assert entered_post.wait(timeout=1)
    sink.emit(event)
    sink.emit(event)
    assert sink.dropped_events == 1
    release_post.set()
    sink.close(timeout_s=1)
