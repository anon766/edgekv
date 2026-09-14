# <ID> — <one-line title>

> Copy this file to `experiments/<ID>/result.md` and fill it in. Delete the quoted
> guidance as you go.
>
> **Write for someone who joined the project this morning.** In week 12 that person
> will be a teammate reconstructing why a number is what it is — and it may be you.
> If a sentence only makes sense to someone who was in the room, rewrite it.
>
> Rules of thumb:
> - Expand every internal label the first time it appears in the document. Not "P2
>   holds" but "P2 — our prediction that the autolab timescale, not just network
>   bandwidth, is what breaks existing systems — holds."
> - Link `docs/09-glossary.md` for shared vocabulary; define anything domain-specific
>   inline.
> - Name the actual file, function and command. "We replayed the trace" is not
>   reproducible; `edgekv.analysis.retimed_gaps` is.
> - A metric is not self-explanatory. Say what it measures, in what units, and what a
>   change in it would *mean for the project*.

## 1. Why we ran this

> Two or three paragraphs, in this order:
> 1. **The project.** One or two sentences a newcomer can follow, with no acronyms.
> 2. **The specific question**, and which decision it informs. What would we do
>    differently depending on how it comes out?
> 3. **Where it sits in the plan** — which phase, what it blocks, what it unblocks.
>
> If you cannot name a decision this changes, reconsider whether to run it.

## 2. Inputs

> Everything needed to reproduce, with provenance. Vague inputs make a result
> unciteable later.

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| | | | | SHA256 from `data/manifest.yaml` |

> For each: where it came from, who collected it, and any known bias or limitation
> that affects *this* experiment.

**Code**

| Path | Role | Version |
|---|---|---|
| | | git SHA; for submodules, the pinned SHA |

**Configuration** — every parameter, including the `calibration/*.yaml` used and
whether it is measured or from `literature_defaults.yaml` (results built on the
latter are **UNCALIBRATED**).

## 3. What we did

> The actual procedure, in enough detail to repeat without reading the code. State
> the modelling choices and *why* — a reader must be able to disagree with a choice
> without first reverse-engineering it.
>
> Note explicitly whether this is policy-independent characterization (may run before
> the hypothesis is frozen) or policy evaluation (may not). See the freeze rule in
> `docs/00-hypothesis.md`.

## 4. Metrics — what we measured and what it means here

> One subsection per metric. For each: **definition**, **units**, **why it matters in
> this project specifically**, and **what a change would imply**. Do not assume
> "hit rate" is self-explanatory; say what a hit is over, and what a miss costs.

## 5. Results

> Tables and figures. Lead with the number that answers Section 1's question. Report
> what you found, not what you hoped — including runs that disagreed.

## 6. What this means

> Interpretation against the question. Be explicit about which parts are established
> and which are suggestive. If it supports a hypothesis, say which and how strongly;
> if it undermines one, say so plainly and name the criterion in
> `docs/00-hypothesis.md` that was triggered.

## 7. Limitations and threats to validity

> **Mandatory. An empty section here means the section was not thought about.**
> Confounds, artifacts of our own construction, things the data cannot support, and
> what would be needed to close each gap.

## 8. Reproduce

```bash
# exact command(s), runnable from a clean checkout
```

> Runtime, hardware, and anything that must be fetched first.

## 9. Verdict and next step

> PASS / FAIL / INCONCLUSIVE against Section 1's question, and the concrete next
> action with an owner. Mirror a summary into `docs/04-experiment-log.md`.
