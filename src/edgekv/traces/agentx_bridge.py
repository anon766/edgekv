"""Load AgentX events through the forked upstream loader.

Upstream (third_party/agentic-kv-cache) is a flat-module codebase, not a package, so
its `src/` has to go on sys.path. Doing that in one place keeps the path hack out of
every analysis script.

We deliberately reuse upstream's loader rather than reimplementing it: the AgentX
block hashes are session-local, and upstream namespaces them per session to model
zero cross-session sharing (the conservative choice). Re-deriving that ourselves
would risk silently changing the trace semantics between E0 and everything after it.
"""
from __future__ import annotations

import sys

from ..paths import REPO

# Anchored on paths.REPO (honours EDGEKV_ROOT), not __file__: the runner jobs import from a src
# snapshot inside the run directory, which has no third_party/ (smoke 15387598 died on this).
_UPSTREAM = REPO / "third_party" / "agentic-kv-cache"


def _ensure_path() -> None:
    p = str(_UPSTREAM / "src")
    if p not in sys.path:
        sys.path.insert(0, p)
    if not (_UPSTREAM / "data" / "agentx.pkl").exists():
        raise SystemExit(
            f"missing {_UPSTREAM}/data/agentx.pkl\n"
            f"run: cd {_UPSTREAM} && ./fetch_data.sh"
        )


def load_events(n_sessions: int = 120, arrival_window_s: float = 7200.0, seed: int = 0):
    """-> (events, block_size). Events are (t, session_idx, chain, in_tokens, api_s).

    `api_s` is the LLM call duration. The TOOL-CALL duration is the gap between one
    response finishing and the next request arriving: t_i - (t_{i-1} + api_{i-1}).
    See edgekv.traces.retime.
    """
    _ensure_path()
    from traces import AGENTX_BLOCK, agentx, agentx_events

    sessions = agentx(None)
    if n_sessions > len(sessions):
        # T4 (2026-10-16): the trace has 393 sessions; a load sweep needs more. Tile them.
        # Each copy is a new session index, so upstream namespaces its blocks apart (no
        # sharing with its original) and retime reseeds its gaps per (seed, sid). For
        # n_sessions <= 393 this is upstream's own slice, byte for byte.
        reps = -(-n_sessions // len(sessions))
        sessions = (sessions * reps)[:n_sessions]
    else:
        sessions = sessions[:n_sessions]
    return agentx_events(sessions, arrival_window_s, seed), AGENTX_BLOCK


def upstream_cache(cap_blocks: int, block_size: int):
    """A fresh upstream Cache with LRU-leaf — the baseline, unmodified."""
    _ensure_path()
    from replay import Cache, LRULeaf

    return Cache(cap_blocks, LRULeaf(), block_size)
