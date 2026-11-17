"""Run the regular tier sweep on Malhar's named-tool trace.

This entry point accepts the same sweep options as ``edgekv.analysis.tier_sweep``;
the only default change is the trace source. For example:

    python -m edgekv.analysis.malhar_tool_profile --regimes coding,lab_slow \
        --sessions 8,16,32 --policies lru_drop,trace_return_by_tool_drop,residual_life_estimator
"""
from __future__ import annotations

import sys

from ..traces.malhar_bridge import DEFAULT_TRACE, load_malhar_events
from .tier_sweep import main as tier_sweep_main

__all__ = ["DEFAULT_TRACE", "load_malhar_events", "main"]


def main() -> None:
    # Put the Malhar default first so an explicit --trace supplied by the caller
    # remains an override, with all other options parsed by tier_sweep unchanged.
    sys.argv = [sys.argv[0], "--trace", str(DEFAULT_TRACE), *sys.argv[1:]]
    tier_sweep_main()


if __name__ == "__main__":
    main()
