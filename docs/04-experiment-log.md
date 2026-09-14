# Experiment log

**Append-only.** Newest at the bottom. Record failed, abandoned, and
hypothesis-contradicting runs too — those are the most valuable lines in this file.

Format:

```
## YYYY-MM-DD — <who> — <experiment id> — <one-line outcome>
config:       experiments/<dir>/config.yaml
git_sha:      <parent repo sha>
calibration:  calibration/<file>.yaml  (sha: <sha>)
ran on:       <machine>
result:       <what happened, including numbers>
verdict:      PASS / FAIL / INCONCLUSIVE — <against which prediction in 00-hypothesis.md>
notes:        <surprises, doubts, what you'd do differently>
```

---

## 2026-09-14 — dax — E-none — repository scaffolded

No experiment yet. Tree created, docs stubbed, submodules pending.
Next: E0 replication of `agentic-kv-cache` on this laptop (CPU-only, no blockers).
