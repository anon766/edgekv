# Contributing

Four-person project. These rules exist so that in week 12 we can still tell which
number came from which code and which hardware.

## Branches and PRs

- `main` is protected. No direct pushes.
- Branch names: `<initials>/<area>-<short-desc>`, e.g. `dv/sim-tier-model`.
- Every PR gets one review from someone who does not own that area (see
  "Ownership"). Reviewing a 3-line PR takes 2 minutes; do it same-day.
- Keep PRs under ~400 lines where you can. Split scaffolding from logic.

## Ownership

| Owner | Area | Merge authority |
|---|---|---|
| dax (P1) | Repo, `src/edgekv/sim/`, `tiers.py`, policy ABC | `src/edgekv/sim/` |
| P2 | Calibration + real systems (PACE, Azure, Jetson, 3090, vLLM, LMCache) | `calibration/`, `scripts/remote/`, `src/edgekv/calib/` |
| P3 | Workloads: trace loaders, `retime.py`, `labgen`, trace outreach | `src/edgekv/traces/`, `src/edgekv/labgen/` |
| P4 | Literature matrix, policy reimplementations, analysis + figures | `docs/02-sota-matrix.md`, `src/edgekv/analysis/` |

Ownership means "merges and is accountable", not "only person who may touch it".

## Submodules — the rule people forget

**A submodule pointer change is its own commit in the parent repo.** The sequence
is always:

```bash
cd third_party/<repo>
git checkout -b my-branch && <edit> && git commit && git push   # commit INSIDE the submodule
cd ../..
git add third_party/<repo>                                      # then bump the pointer
git commit -m "bump <repo> to <sha>: <why>"
```

If you skip the second half, your teammates get your parent-repo commit pointing at
a SHA they cannot fetch, and `git submodule update` fails for everyone.

Each submodule is one of three kinds, recorded in `docs/02-sota-matrix.md`:

1. **read-only** — pinned upstream SHA, never edited.
2. **patched** — upstream SHA + a patch in `patches/<repo>.patch`, applied by
   `scripts/bootstrap.sh`. Use for small edits; survives upstream updates and the
   diff is reviewable.
3. **forked** — we own a fork under the project account and the submodule points at
   it, so everyone can push. Use when edits are substantial.
   Keep `git remote add upstream <original>` so we can still rebase.

Do not copy code out of `third_party/Uni-Lab-OS` into `src/` — it is GPL-3.0 and we
are MIT. Read it, cite it, reimplement.

## Experiments

Every experiment lives in `experiments/<name>/` and contains at minimum:

- `README.md` — what question this answers, and what result would mean what
- `config.yaml` — every parameter, including which `calibration/*.yaml` it used
- `run.sh` — reproduces the result from a clean checkout
- `result.md` — **written from `experiments/TEMPLATE.md`**

### Write-ups are for someone who joined this morning

`experiments/TEMPLATE.md` is the required structure, and it is not bureaucracy. In
week 12 somebody will need to reconstruct why a number is what it is, and that
somebody is usually you. A write-up that only makes sense to whoever was in the room
is a write-up we will not be able to use.

Every `result.md` must cover, in order: **why we ran it** (the project in plain terms,
the specific question, which decision it changes) · **inputs** (data with provenance,
license and checksum; code with paths and pinned SHAs; every config parameter) ·
**what we did** (enough to repeat without reading the code, with modelling choices
stated so a reader can disagree) · **metrics** (each one defined, in units, with what
it means *in this project* and what a change would imply) · **results** · **what it
means** · **limitations and threats to validity** (mandatory — an empty section means
it was not thought about) · **how to reproduce** · **verdict and next step**.

Expand every internal label the first time it appears. Not "P2 holds" but "P2 — our
prediction that the autolab timescale, not just bandwidth, is what breaks existing
systems — holds." Link `docs/09-glossary.md` for shared vocabulary.

`E0-replication`, `F2-working-set` and `F3-retimed-gaps` are the worked examples.

Every results file embeds `git_sha` (parent repo) and `calibration_sha`. A plot
without those is not evidence.

`docs/04-experiment-log.md` is **append-only** and records failed and abandoned runs
too. A run that disagreed with our hypothesis is the most valuable line in the file;
do not quietly delete it.

## Calibration discipline

`calibration/literature_defaults.yaml` holds numbers copied from published papers so
the simulator runs before anyone has cluster access. **Any figure produced with it
must be watermarked `UNCALIBRATED`** (`edgekv.analysis` does this automatically when
the config names that file). Replace it with measured values as they land.
