# Tests

`python -m pytest`

These are not coverage theatre. Each one guards an invariant whose violation would
produce plausible-looking numbers that are wrong — the worst failure mode available
to a simulation project.

Invariants to add as the code lands (W2–W3):

- **`Belady >= every policy >= random`, on every run.** The single cheapest check
  that a policy implementation is sane. Assert it in the sweep itself, not only here.
- Radix invariants ported from upstream: prefix-contiguous hits, no eviction of a
  block with resident children, in-flight chain pinned.
- `server_only` with LRU-leaf and `Decision("drop")` reproduces upstream's numbers
  exactly — the bridge proving our rewrite didn't change the baseline.
