# EdgeKV

Agent-aware KV-cache memory management for an **edge-server** regime, targeting
autonomous-laboratory ("autolab") agent workloads.

**Phase I (weeks 1–4) — falsify or confirm:** SOTA agent-aware KV-cache systems
(TokenCake, CacheScout, CacheWise, KVFlow, CacheTTL) assume a server-only model:
one large HBM pool, a fast *local* DRAM/NVMe offload tier, and seconds-scale tool
calls. We reimplement them behind a common policy API in a multi-tier simulator and
map where they lose to plain LRU once the offload target is across a
bandwidth-limited link and tool calls take minutes to hours. Deliverable: a phase
diagram.

**Phase II (weeks 5–14) — build:** design and evaluate our own edge-server-native,
agent-aware KV-cache manager for the autolab case, on the same harness.

## Quickstart

```bash
git clone --recurse-submodules <repo-url> && cd edgekv
./scripts/bootstrap.sh      # venv, deps, submodule patches
./scripts/fetch_traces.sh   # ~1.1 GB, checksummed against data/manifest.yaml
./scripts/verify_data.sh    # confirm SHA256s
python -m pytest            # sanity
```

Everything in Phase I weeks 1 and 4 runs on a CPU laptop. See
[`docs/01-system-model.md`](docs/01-system-model.md) for what needs a GPU and where.

## New here, or a new Claude session?

`CLAUDE.md` is the durable context and is loaded automatically by Claude Code.
`docs/10-handoff.md` is where things stand right now and what to do next.

## Map

| Path | What |
|---|---|
| `docs/00-hypothesis.md` | The preregistered claim and what would falsify it. **Read first.** |
| `docs/01-system-model.md` | The edge-server model we simulate; local vs. remote work split. |
| `docs/02-sota-matrix.md` | Every SOTA system: its assumptions, knobs, and our reimpl status. |
| `docs/03-workloads.md` | Every trace: provenance, license, statistics. |
| `docs/04-experiment-log.md` | Append-only record of every run, including failures. |
| `docs/05-outreach.md` | Trace-access requests to other labs. |
| `docs/06-design.md` | Phase II: our system's design. |
| `src/edgekv/sim/` | The simulator. `tiers.py` is our contribution. |
| `experiments/E*/` | One directory per experiment: `run.sh` + `config.yaml` + `README.md`. |
| `calibration/` | Measured hardware constants. Figures built from `literature_defaults.yaml` are UNCALIBRATED. |
| `third_party/` | Submodules. Upstream licenses apply. |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) before your first PR — especially the
submodule rule.
