"""Duration-aware decorators for synchronous and asynchronous tools."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import math
import time
import uuid
from collections.abc import Callable
from typing import Any, TypeVar, overload

from edgekv_client.session import SessionState, current_session

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])
DurationSpec = float | int | Callable[..., float | int | None] | None


def _resolve_duration(
    spec: DurationSpec, args: tuple[Any, ...], kwargs: dict[str, Any], maximum: float | None
) -> tuple[float | None, str]:
    if spec is None:
        return None, "none"
    try:
        value = spec(*args, **kwargs) if callable(spec) else spec
    except Exception:
        logger.exception("Could not resolve EdgeKV tool duration")
        return None, "none"
    if value is None:
        return None, "none"
    try:
        if isinstance(value, bool):
            raise TypeError("duration must be a number, not bool")
        duration = float(value)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("duration must be finite and non-negative")
        if maximum is not None:
            duration = min(duration, maximum)
        return duration, "declared"
    except Exception:
        logger.exception("Invalid EdgeKV tool duration")
        return None, "invalid"


def _begin(
    state: SessionState,
    call_id: str,
    tool_name: str,
    duration: float | None,
    source: str,
) -> float:
    now = time.perf_counter()
    with state.lock:
        if not state.outstanding:
            state.wait_started_at = now
            state.wait_call_count = 0
            state.wait_declared_durations.clear()
        state.outstanding.add(call_id)
        state.wait_call_count += 1
        if duration is not None:
            state.wait_declared_durations.append(duration)
    event: dict[str, str | float | None] = {
        "type": "tool_start",
        "session_id": state.session_id,
        "tool_call_id": call_id,
        "tool_name": tool_name,
        "duration_s": duration,
        "duration_source": source,
        "client_ts": time.time(),
    }
    state.emit(event)
    return now


def _finish(
    state: SessionState,
    call_id: str,
    tool_name: str,
    status: str,
    started_at: float,
    estimate_key: tuple[str, str],
    source: str,
) -> None:
    ended_at = time.perf_counter()
    actual = max(0.0, ended_at - started_at)
    state.observe_duration(estimate_key, actual)
    with state.lock:
        state.outstanding.discard(call_id)
        if not state.outstanding and state.wait_started_at is not None:
            state.completed_actual_duration_s = max(0.0, ended_at - state.wait_started_at)
            state.wait_started_at = None
            state.completed_waits += 1
            alpha = state.config.learned_duration_alpha
            state.wait_ema_s = (state.completed_actual_duration_s if state.wait_ema_s is None
                                else alpha * state.completed_actual_duration_s + (1 - alpha) * state.wait_ema_s)
    state.emit(
        {
            "type": "tool_end",
            "session_id": state.session_id,
            "tool_call_id": call_id,
            "tool_name": tool_name,
            "status": status,
            "duration_source": source,
            "client_ts": time.time(),
        }
    )


@overload
def edgekv_tool(function: F, /) -> F: ...


@overload
def edgekv_tool(
    *,
    duration_s: DurationSpec = None,
    name: str | None = None,
    max_duration_s: float | None = None,
    emit_events: bool = True,
    bucket_fn: Callable[..., str] | None = None,
) -> Callable[[F], F]: ...


def edgekv_tool(
    function: F | None = None,
    /,
    *,
    duration_s: DurationSpec = None,
    name: str | None = None,
    max_duration_s: float | None = None,
    emit_events: bool = True,
    bucket_fn: Callable[..., str] | None = None,
):
    """Decorate a sync or async tool with EdgeKV start/end events."""
    if max_duration_s is not None and (not math.isfinite(max_duration_s) or max_duration_s < 0):
        raise ValueError("max_duration_s must be finite and non-negative")

    def decorate(func: F) -> F:
        tool_name = name or func.__name__

        def context(args, kwargs):
            state = current_session()
            if state is None or not emit_events or not state.config.enabled:
                return None
            declared, source = _resolve_duration(
                duration_s,
                args,
                kwargs,
                max_duration_s if max_duration_s is not None else state.config.max_duration_s,
            )
            key_bucket = ""
            if bucket_fn is not None:
                try:
                    key_bucket = str(bucket_fn(*args, **kwargs))
                except Exception:
                    logger.exception("EdgeKV duration bucket function failed")
            estimate_key = (tool_name, key_bucket)
            if declared is None and source == "none":
                learned = state.learned_duration(estimate_key)
                if learned is not None:
                    declared, source = learned, "learned"
            return state, declared, source, estimate_key

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                context_data = context(args, kwargs)
                if context_data is None:
                    return await func(*args, **kwargs)
                state, declared, source, estimate_key = context_data
                call_id = str(uuid.uuid4())
                started_at = _begin(state, call_id, tool_name, declared, source)
                status = "ok"
                try:
                    return await func(*args, **kwargs)
                except asyncio.CancelledError:
                    status = "cancelled"
                    raise
                except BaseException:
                    status = "error"
                    raise
                finally:
                    _finish(
                        state,
                        call_id,
                        tool_name,
                        status,
                        started_at,
                        estimate_key,
                        source,
                    )

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            context_data = context(args, kwargs)
            if context_data is None:
                return func(*args, **kwargs)
            state, declared, source, estimate_key = context_data
            call_id = str(uuid.uuid4())
            started_at = _begin(state, call_id, tool_name, declared, source)
            status = "ok"
            try:
                return func(*args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                _finish(
                    state,
                    call_id,
                    tool_name,
                    status,
                    started_at,
                    estimate_key,
                    source,
                )

        return sync_wrapper  # type: ignore[return-value]

    if function is not None:
        return decorate(function)
    return decorate
