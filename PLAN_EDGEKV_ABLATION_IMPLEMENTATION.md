# Implementation Plan: EdgeKV Ablation Profiles and Pilot Tooling

Companion to [`PLAN_EDGEKV_ABLATIONS.md`](PLAN_EDGEKV_ABLATIONS.md). This plan describes the code needed before the PACE pilot can run.

## 1. Independent placement and fetch profiles

Add two explicit configuration values to the EdgeKV offloading configuration:

- `placement_profile`: `stock` or `edgekv`.
- `fetch_profile`: `stock` or `edgekv`.

Validate values at configuration load and record both in the run manifest and startup logs. The four combinations must have clear semantics:

- **stock / stock:** use vLLM `TieringOffloadingManager`, LRU staging policy, write-through tier placement, and demand fetch.
- **edgekv / stock:** apply EdgeKV staging eviction and retain/offload/drop/write-back decisions; use vLLM demand fetch at request arrival, with EdgeKV JIT and fetch admission disabled.
- **stock / edgekv:** keep vLLM LRU/write-through placement; add EdgeKV session tracking, JIT scheduling, and fetch-versus-recompute admission.
- **edgekv / edgekv:** current full EdgeKV behavior.

Refactor the EdgeKV manager so placement hooks and fetch hooks can be enabled independently. The stock-placement/custom-fetch case must preserve the parent tiering manager’s placement lifecycle while attaching only the EdgeKV fetch controller. Do not simulate this combination by merely changing a label or cache-policy name. Keep GPU block eviction unchanged.

The pilot arm names map to these profiles: `lru`, `tiering_lru`, `edgekv_place_stock_fetch`, `edgekv_stock_place_fetch`, and `edgekv_lazy`. The first two are existing baseline arms; the mixed names are new mappings.

## 2. Synthetic one-second gap mode

Add an explicit timing mode to `simdrive` for a fixed tool wait, configured as `stress_1s`. For each non-final request, the next request must be submitted one second after the previous response completes, and the request must declare that same one-second duration to vLLM. Preserve the existing `lab_fast` and `lab_mid` trace-retiming behavior.

Record the timing mode and exact gap in the run manifest and request rows. Reject unsupported timing-mode values before server startup. Label this as synthetic stress data in reports and figures.

## 3. PACE pilot array and automatic report job

Add a pilot array script that maps array indices deterministically across five arms × three gap patterns × two output modes (`fixed:1`, `fixed:64`). Use seed 0, 6 sessions, at most 6 requests, `sim` schedule, the selected common model/calibration/link, and same-node TCP server. Each task runs one independent cell and writes to a unique run directory.

Add a submission wrapper that:

1. Submits array tasks 0–29 with a configurable concurrency cap (default 6).
2. Submits the CPU report/figure job with an `afterany` dependency on the array, so failed cells are reported rather than silently omitted.
3. Prints the array ID, report job ID, and pilot tag.

User command after implementation:

```bash
bash scripts/remote/pace/e6_ablation_pilot.sh
```

The report job must identify missing, failed, or incomplete cells in its completeness table and only draw comparisons supported by available paired cells.

## 4. Reproducible report and plotting module

Add `edgekv.analysis.e6_ablation_figs` with CLI arguments for a run-directory glob and output directory. Load manifests, summaries, request records, and decision/link counters; validate profile/gap/seed/mode fields before aggregation.

Produce a machine-readable summary CSV and plotted-data CSVs, plus PNG and PDF figures for placement/fetch interaction, solo-rule effects, throughput and p95-TTFT versus concurrency, and TTFT-throughput trade-offs. Use fixed colors, labels, ordering, and deterministic seed aggregation. Include a figure-completeness report and list excluded runs with reasons. Regeneration from the same run directories must yield the same data and figure contents.

## 5. Acceptance checks

- CPU-level tests cover all four profile combinations and assert which placement and fetch hooks execute.
- Test the fixed-gap mode for exactly one-second sleeps/declarations and correct final-request handling.
- Test report aggregation for missing arms, failed requests, warmups, overlapping request windows, and deterministic seed grouping.
- Before the pilot, run one PACE smoke per profile and confirm expected manager/policy startup logs and decision events. The pilot is ready when all 30 cells are represented or their failures are explicitly reported and the plotting command completes.

## Assumptions

- The main stock baseline is `tiering_lru`; plain `lru` remains an overall no-offload reference.
- `lab_fast` and `lab_mid` continue using the existing AgentX retiming definitions. Only `stress_1s` is synthetic.
- All pilot arms use the same model, GPU class/calibration, `lan_40g` link shaping, and local TCP KV service to isolate policy effects.
