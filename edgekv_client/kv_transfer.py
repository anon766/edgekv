"""Bridge from the tool decorator to the EdgeKV vLLM plugin's request contract.

The fork-free plugin (`src/edgekv/vllm_ext`, E6) learns about a session from the
``kv_transfer_params`` field of each ``/v1/completions`` request::

    {"session_id": "s3", "ordinal": 4, "declared_duration_s": 420.0 | null,
     "final": false, "launch_wave": 0 | null, "n_tokens": 31744}

``declared_duration_s`` is the tool wait that FOLLOWS the request (the orchestrator in
``simdrive`` knows it from the trace). A real agent does not: the model's reply decides which
tool runs next. So this module offers two channels, used together:

1. :func:`edgekv_kv_transfer_params` -- the request-time estimate, attached to the next LLM
   request: an explicit plan (``next_wait_s``) if the agent has one, else the session's typical
   completed wait (an EMA the decorator keeps), else ``config.default_wait_s``. ``0`` means
   "the next request follows at once", which the plugin treats as *retain* -- the safe default.
2. :class:`DeclarationSink` -- at ``tool_start``, when the decorator knows the declared
   duration, it sends a *control request*: a one-token completion whose
   ``kv_transfer_params`` carries ``declare: true``. The plugin is to treat it like its ``jit``
   control requests (update the session's declared return, run the stall gate, re-arm the JIT
   fetch) instead of as a new request. Until the plugin handles ``declare`` this sink must not
   be pointed at a live EdgeKV server: the current plugin would read the control request as the
   session's next request. See README.md "Driving the EdgeKV plugin".

Nothing here imports vLLM or the plugin; the contract is mirrored from
``edgekv.vllm_ext.sessions.parse_params`` and checked by that module's tests on the plugin side.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Mapping
from http.client import HTTPException
from threading import Lock
from urllib.error import URLError
from urllib.request import Request, urlopen

from edgekv_client.events import EventSink, Scalar
from edgekv_client.session import current_session

logger = logging.getLogger(__name__)

KV_PARAM_KEYS = ("session_id", "ordinal", "declared_duration_s", "final", "launch_wave", "n_tokens")


def edgekv_kv_transfer_params(
    next_wait_s: float | None = None,
    *,
    final: bool = False,
    n_tokens: int = 0,
    launch_wave: int | None = None,
) -> dict[str, dict[str, Scalar]]:
    """``kv_transfer_params`` for the next OpenAI-compatible request, in the plugin's contract.

    Returns ``{"kv_transfer_params": {...}}`` to merge into the request body (``extra_body`` with
    the OpenAI client), or ``{}`` when no EdgeKV session is active. Consumes one ordinal per call,
    like :func:`edgekv_client.edgekv_request_args`. The declared duration is, in order:
    ``next_wait_s``; the session's EMA of completed waits; ``config.default_wait_s``. A ``final``
    request declares nothing (``declared_duration_s: null``), which the plugin reads as
    "no further request".
    """
    try:
        state = current_session()
        if state is None or not state.config.enabled:
            return {}
        with state.lock:
            if final:
                declared, source = None, "final"
            elif next_wait_s is not None:
                declared, source = max(0.0, float(next_wait_s)), "declared"
            elif state.wait_ema_s is not None:
                declared, source = state.wait_ema_s, "learned"
            else:
                declared, source = float(state.config.default_wait_s), "default"
            values: dict[str, Scalar] = {
                "session_id": state.session_id,
                "ordinal": state.turn,
                "declared_duration_s": declared,
                "final": bool(final),
                "launch_wave": launch_wave,
                "n_tokens": int(n_tokens or 0),
                "declaration_source": source,
            }
            state.turn += 1
            return {"kv_transfer_params": values}
    except Exception:
        logger.exception("Failed to create EdgeKV kv_transfer_params")
        return {}


class DeclarationSink:
    """Event sink that turns ``tool_start`` into an EdgeKV control request.

    Forwards every event to ``inner`` (Masih's HTTP sink, a recorder, or nothing) and, for a
    ``tool_start`` that carries a duration, posts a one-token completion to
    ``{base_url}/v1/completions`` with ``kv_transfer_params = {"session_id", "declare": true,
    "declared_duration_s", "tool_call_id", "ordinal"}``. Delivery is asynchronous on a bounded
    queue so a tool never waits on the engine; failures are counted and logged, never raised.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        inner: EventSink | None = None,
        timeout_s: float = 2.0,
        queue_size: int = 128,
        retries: int = 1,
        retry_backoff_s: float = 0.05,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.inner = inner
        self.timeout_s = timeout_s
        self.retries = retries
        self.retry_backoff_s = retry_backoff_s
        self._queue: queue.Queue[dict | None] = queue.Queue(queue_size)
        self._closed = threading.Event()
        self._lock = Lock()
        self.sent = 0
        self.dropped = 0
        self.failures = 0
        self._worker = threading.Thread(target=self._run, name="edgekv-declare", daemon=True)
        self._worker.start()

    # --- EventSink -------------------------------------------------------------------------
    def emit(self, event: Mapping[str, Scalar]) -> None:
        if self.inner is not None:
            try:
                self.inner.emit(event)
            except Exception:
                logger.exception("EdgeKV inner event sink failed")
        if event.get("type") != "tool_start" or event.get("duration_s") is None:
            return
        if self._closed.is_set():
            with self._lock:
                self.dropped += 1
            return
        state = current_session()
        body = {
            "model": self.model,
            "prompt": "\n",
            "max_tokens": 1,
            "temperature": 0,
            "kv_transfer_params": {
                "session_id": event.get("session_id"),
                "declare": True,
                "declared_duration_s": float(event["duration_s"]),
                "tool_call_id": event.get("tool_call_id"),
                "ordinal": state.turn - 1 if state is not None else None,   # the request this wait follows
            },
        }
        try:
            self._queue.put_nowait(body)
        except queue.Full:
            with self._lock:
                self.dropped += 1

    def close(self, timeout_s: float = 1.0) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout_s)
        close = getattr(self.inner, "close", None)
        if close is not None:
            close(timeout_s=timeout_s)

    # --- transport ---------------------------------------------------------------------------
    def _post(self, body: dict) -> bool:
        request = Request(
            f"{self.base_url}/v1/completions",
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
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
            ok = False
            for attempt in range(self.retries + 1):
                try:
                    ok = self._post(item)
                except (HTTPException, OSError, TimeoutError, URLError, ValueError):
                    ok = False
                if ok:
                    break
                if attempt < self.retries:
                    time.sleep(self.retry_backoff_s * (2**attempt))
            with self._lock:
                if ok:
                    self.sent += 1
                else:
                    self.failures += 1
            if not ok:
                logger.warning("EdgeKV declaration request failed for session %s",
                               item["kv_transfer_params"].get("session_id"))
            self._queue.task_done()
