"""Context-local session and per-wait tool accounting."""

from __future__ import annotations

import contextvars
import functools
import logging
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Context
from dataclasses import dataclass, field
from threading import RLock

from edgekv_client.config import EdgeKVClient, EdgeKVConfig
from edgekv_client.events import EventSink, RecordingEventSink, Scalar

logger = logging.getLogger(__name__)
_estimate_lock = RLock()
_duration_averages: dict[tuple[str, str], float] = {}
_duration_counts: defaultdict[tuple[str, str], int] = defaultdict(int)


@dataclass
class SessionState:
    session_id: str
    sink: EventSink
    config: EdgeKVConfig
    client: EdgeKVClient | None = None
    turn: int = 0
    outstanding: set[str] = field(default_factory=set)
    wait_started_at: float | None = None
    wait_call_count: int = 0
    wait_declared_durations: list[float] = field(default_factory=list)
    completed_actual_duration_s: float = 0.0
    completed_waits: int = 0
    wait_ema_s: float | None = None   # EMA of completed wait durations; the request-time declaration fallback
    lock: RLock = field(default_factory=RLock)

    def emit(self, event: dict[str, Scalar]) -> None:
        if not self.config.enabled:
            return
        try:
            self.sink.emit(event)
        except Exception:
            logger.exception("EdgeKV event sink failed; continuing tool execution")

    def learned_duration(self, key: tuple[str, str]) -> float | None:
        if self.client is not None:
            return self.client.learned_duration(key)
        with _estimate_lock:
            return _duration_averages.get(key)

    def observe_duration(self, key: tuple[str, str], duration_s: float) -> None:
        if self.client is not None:
            self.client.observe_duration(key, duration_s)
            return
        with _estimate_lock:
            previous = _duration_averages.get(key)
            alpha = self.config.learned_duration_alpha
            _duration_averages[key] = (
                duration_s if previous is None else alpha * duration_s + (1 - alpha) * previous
            )
            _duration_counts[key] += 1


_current_session: contextvars.ContextVar[SessionState | None] = contextvars.ContextVar(
    "edgekv_current_session", default=None
)


def current_session() -> SessionState | None:
    return _current_session.get()


@contextmanager
def edgekv_session(
    session_id: str,
    client: EdgeKVClient | EventSink | None = None,
    *,
    config: EdgeKVConfig | None = None,
) -> Iterator[SessionState]:
    """Set the current EdgeKV session for the duration of a context."""
    if isinstance(client, EdgeKVClient):
        session_config = config or client.config
        sink = client.sink
        client_state = client
    else:
        session_config = config or EdgeKVConfig()
        sink = client or RecordingEventSink()
        client_state = None
    state = SessionState(session_id, sink, session_config, client_state)
    token = _current_session.set(state)
    try:
        yield state
    finally:
        _current_session.reset(token)


def run_in_copied_context(function, /, *args, **kwargs):
    """Run a callable now with the current context copied."""
    copied: Context = contextvars.copy_context()
    return copied.run(function, *args, **kwargs)


def copy_context_callable(function, /, *args, **kwargs):
    """Capture the current context in a callable suitable for a new thread."""
    copied: Context = contextvars.copy_context()
    return functools.partial(copied.run, function, *args, **kwargs)
