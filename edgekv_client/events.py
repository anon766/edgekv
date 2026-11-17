"""Event sink interfaces and asynchronous HTTP transport."""

import json
import logging
import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import HTTPException
from threading import Lock
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

Scalar = str | int | float | bool | None
logger = logging.getLogger(__name__)


class EventSink(Protocol):
    def emit(self, event: Mapping[str, Scalar]) -> None:
        """Accept an event without raising into the decorated tool."""


class RecordingEventSink:
    """Thread-safe in-memory event sink."""

    def __init__(self) -> None:
        self.events: list[dict[str, Scalar]] = []
        self._lock = Lock()

    def emit(self, event: Mapping[str, Scalar]) -> None:
        with self._lock:
            self.events.append(dict(event))


@dataclass
class _QueuedEvent:
    event: dict[str, Scalar]
    acknowledged: threading.Event | None = None


class HttpEventSink:
    """Deliver tool events on a bounded background queue."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 0.05,
        queue_size: int = 128,
        retries: int = 2,
        retry_backoff_s: float = 0.05,
        start_ack_timeout_s: float | None = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.retry_backoff_s = retry_backoff_s
        self.start_ack_timeout_s = start_ack_timeout_s or timeout_s
        self._queue: queue.Queue[_QueuedEvent | None] = queue.Queue(queue_size)
        self._closed = threading.Event()
        self._lock = Lock()
        self.dropped_events = 0
        self.delivery_failures = 0
        self.start_ack_timeouts = 0
        self._worker = threading.Thread(target=self._run, name="edgekv-event-sink", daemon=True)
        self._worker.start()

    def emit(self, event: Mapping[str, Scalar]) -> None:
        if self._closed.is_set():
            with self._lock:
                self.dropped_events += 1
            return
        event_copy = dict(event)
        kind = event_copy.get("type")
        ack = threading.Event() if kind == "tool_start" else None
        try:
            self._queue.put_nowait(_QueuedEvent(event_copy, acknowledged=ack))
        except queue.Full:
            with self._lock:
                self.dropped_events += 1
            return
        if ack is not None and not ack.wait(self.start_ack_timeout_s):
            with self._lock:
                self.start_ack_timeouts += 1

    def close(self, timeout_s: float = 1.0) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            with self._lock:
                self.dropped_events += 1
        self._worker.join(timeout_s)

    def _post(self, event: Mapping[str, Scalar]) -> bool:
        kind = event.get("type")
        if kind not in {"tool_start", "tool_end"}:
            return False
        request = Request(
            f"{self.base_url}/edgekv/{kind}",
            data=json.dumps(event, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_s) as response:
            return 200 <= response.status < 300

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._closed.is_set():
                    return
                continue
            if item is None:
                self._queue.task_done()
                return
            success = False
            for attempt in range(self.retries + 1):
                try:
                    success = self._post(item.event)
                except (
                    HTTPException,
                    OSError,
                    TimeoutError,
                    TypeError,
                    URLError,
                    ValueError,
                ):
                    success = False
                if success:
                    break
                if attempt < self.retries:
                    time.sleep(self.retry_backoff_s * (2**attempt))
            if not success:
                with self._lock:
                    self.delivery_failures += 1
                logger.warning("EdgeKV event delivery failed: %s", item.event.get("type"))
            if item.acknowledged is not None:
                item.acknowledged.set()
            self._queue.task_done()
