# E4 — Real-system spot checks

**Owner: P2. Week 4 (one sanity check), then properly in Phase II.**
Jetson as edge, 3090/5090 or Azure GPU VM as server, real WAN or `tc netem`.

## Question

Does the simulator's *ordering* of policies hold on real hardware?

**Not a sweep.** Take the two or three E2 predictions with the largest effect size
and test those points only. Absolute numbers will differ from simulation — say so
explicitly in the writeup rather than hiding it. Ordering is the claim.

## Harness

`third_party/TraceLab/replay/` (`session_runner`) drives vLLM; LMCache provides the
tiered backend and the hook where a policy shim goes. Our retiming maps directly
onto it: scaling `tool_wait_after_ms` in the input CSV is `retime.py` applied to a
live stack, which is what makes a real-hardware test of the autolab timescale
possible at all.

## Week-4 scope

One point, two policies, one link profile. Enough to catch a simulator that is
qualitatively wrong before Phase II is designed on top of it.
