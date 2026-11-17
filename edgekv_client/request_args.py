"""Flat scalar metadata for the next OpenAI-compatible request."""

import logging

from edgekv_client.events import Scalar
from edgekv_client.session import current_session

logger = logging.getLogger(__name__)


def edgekv_request_args() -> dict[str, dict[str, Scalar]]:
    """Return EdgeKV metadata in the OpenAI `vllm_xargs` request field."""
    try:
        state = current_session()
        if state is None or not state.config.enabled:
            return {}
        with state.lock:
            if state.outstanding or state.wait_started_at is not None:
                actual = -1.0
            elif state.wait_call_count:
                actual = state.completed_actual_duration_s
            else:
                actual = -1.0
            values: dict[str, Scalar] = {
                "edgekv_session_id": state.session_id,
                "edgekv_turn": state.turn,
                "edgekv_prev_tools": state.wait_call_count,
                "edgekv_prev_declared_s": max(state.wait_declared_durations, default=-1.0),
                "edgekv_prev_actual_s": actual,
            }
            state.turn += 1
            if not state.outstanding and state.wait_started_at is None:
                state.wait_call_count = 0
                state.wait_declared_durations.clear()
                state.completed_actual_duration_s = 0.0
            return {"vllm_xargs": values}
    except Exception:
        logger.exception("Failed to create EdgeKV request arguments")
        return {}
