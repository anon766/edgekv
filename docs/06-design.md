# Phase II — our system

**Status: EMPTY BY DESIGN.** Do not fill this in before the week-4 go/no-go.

The point of Phase I is to *earn* this document's contents. Writing the design first
and then running experiments to support it is the failure mode this ordering exists
to prevent.

## What week 4 must hand this document

1. The **phase diagram**: for each SOTA policy, where in (bandwidth × RTT ×
   edge-capacity × tool-duration) space it loses to LRU-leaf.
2. The **mechanism** behind each crossing — which of the assumptions A1/A2/A3 in
   `00-hypothesis.md` broke, and how.
3. The **gap-to-Belady** in the edge regime. This bounds how much is actually
   available to win. Check it before promising a number in a proposal or abstract.

## Candidate directions — hypotheses to test, not decisions

Listed so week-4 discussion has a starting point. Each is contingent on the
corresponding Phase I finding; delete the ones the data doesn't support.

- **Action-graph-keyed retention** (if A3 breaks). Evict by position in the autolab
  action graph — UniLabOS A/R/A&R structure, instrument dependency — rather than by
  recency. Unlike CacheScout's online-learned transitions, an autolab agent's next
  action is often *known* from the protocol, not merely predictable.
- **Link as a first-class costed tier** (if A1 breaks). Placement decisions price the
  link explicitly instead of treating offload as free. Includes the decision not to
  offload at all.
- **Discard-and-recompute over long stalls** (if A2 breaks). At hour-scale tool calls,
  the correct action for a large KV may be to drop it and re-prefill later, which
  every SOTA system treats as failure. Requires the recompute-cost curve from E1 to
  make the comparison honest.
- **Link-loss-tolerant degradation.** Behavior when the server is unreachable.
  Untested by any system in the matrix.

## Structure when it is written

`edgekv.py` implements the same `Policy` ABC as the reimplemented SOTA and runs on the
identical harness. That is the whole reason Phase I built the harness the way it did:
the comparison is apples-to-apples by construction, and the reviewer question "did you
tune yours and not theirs?" has a structural answer.

**Acceptance:** beats LRU-leaf *and* all reimplemented SOTA policies in the edge
regime, **while not regressing in `server_only`**. A policy that only wins at the edge
by losing on the server is a tradeoff, not an improvement — report it as one.
