# E1 — Calibration

**Owner: P2. Weeks 2–3. Requires GPU access** (see `docs/01-system-model.md`),
except the CPU-edge part, which runs on any laptop.

## Question

What are the real constants, and does the simulator predict reality?

Measure, never assume. Every number the simulator uses comes from here.

## Outputs

One `calibration/<machine>.yaml` per machine, plus `calibration/link_profiles.yaml`.
Produce them with `python -m edgekv.calib.<benchmark>`; never hand-edit a measured
file. Log each run in `docs/04-experiment-log.md`.

| Measurement | Where | Notes |
|---|---|---|
| Prefill throughput vs. context length | PACE GPU, 3090/5090, Jetson | **Fit the curve, keep the raw points.** Prefill is superlinear; a single tok/s number would flatter every policy equally and hide the effect E2 looks for |
| KV bytes/token | any GPU node | From a **live engine**. GQA/MQA grouping and KV quantization change this by integer factors; getting it wrong rescales every capacity result |
| HBM↔DRAM bandwidth, pinned + pageable | PACE, 3090, Jetson | Measure through LMCache's own backends so the numbers include real software overhead |
| DRAM↔NVMe, sequential + 4K random | all, **including this laptop** | The laptop is a genuine `edge_cpu` node — this is real data, not a stand-in. See DUAL-BLADE (2604.26557) on page-cache thrashing under memory pressure |
| Link: `scripts/remote/link_bench.sh` | needs both endpoints | Sets `measured: true`. See the F-4 runbook below |
| `tc netem` profiles | Jetson + one GPU host | Fills the rest of the sweep space; keep them marked `measured: false` |

## The validation gate — the reason this experiment exists

Replay a TraceLab slice through **real vLLM with APC on**, and through our simulator
with the same config. Compare measured vs. simulated prefix hit rate.

**Use `third_party/TraceLab/replay/` (`session_runner`) as the harness** — it is a
closed-loop, session-aware runner for OpenAI-compatible servers that preserves
`prefix_len`, round order, arrival times and `tool_wait_after_ms`. Do not write a
replay client. Its `examples/multi_session_large.csv` is constructed so the planned
hit rate is the true achievable rate, which makes it a ready-made ground-truth
fixture.

**Gate: if simulated hit rate is not within ~5 points of measured, fix the simulator
before week 4.** Record the number in `docs/04-experiment-log.md` whether it passes
or fails. Every E2 result inherits this error bar, so an unvalidated simulator makes
the phase diagram decorative.

## F-4 runbook — measuring a link

```bash
./scripts/remote/link_bench.sh <ssh-host> <profile-name> [size-MB]
```

**PACE requires the GT VPN from off campus.** Verified 2026-09-14: `github.com:22`
open, `login-ice.pace.gatech.edu:22` and `login-phoenix.pace.gatech.edu:22` both
unreachable from a home network, and ICMP to PACE is blocked entirely (100% loss),
so `ping` is useless there. Connect GlobalProtect (`vpn.gatech.edu`) first; the
script's preflight says so if you forget.

```bash
# 1. VPN up, then confirm
ip -br addr | grep -E 'tun|gpd'
timeout 5 bash -c 'exec 3<>/dev/tcp/login-ice.pace.gatech.edu/22' && echo reachable

# 2. key auth must work unattended -- the script uses BatchMode
ssh -o BatchMode=yes avandevoorde3@login-ice.pace.gatech.edu true && echo OK

# 3. measure both clusters: different allocations, different network paths
./scripts/remote/link_bench.sh avandevoorde3@login-ice.pace.gatech.edu     campus_wan_ice     256
./scripts/remote/link_bench.sh avandevoorde3@login-phoenix.pace.gatech.edu campus_wan_phoenix 256

# 4. paste both YAML blocks into calibration/link_profiles.yaml, fill measured_by
# 5. log both runs in docs/04-experiment-log.md
```

Later, once the Jetson is reachable from the Azure VM, the same script gives the
`cloud_wan` profile — the most realistic edge-server link we will have.

### Three caveats the script records for you

- **`over_vpn`.** A VPN-tunnelled measurement includes tunnel overhead. Arguably
  *more* representative of a real lab-to-cluster link, but it must not be cited as a
  bare network path.
- **Cipher-bound, not line rate.** SSH throughput is limited by AES throughput as
  well as by the network, so the number is a **lower bound**. If downstream comes back
  near 1 Gb/s you are probably cipher-bound; note it rather than reporting line rate.
- **RTT is a TCP handshake, not ICMP.** ~1 RTT, and it works where `ping` does not.
  It includes a little kernel accept latency, so it slightly overestimates.

### Why not `iperf3`

Cluster firewalls block inbound connections, so an iperf3 server on PACE is
unreachable from a laptop and one on a NAT'd laptop is unreachable from PACE. SSH is
the one channel open in both directions. `iperf3` is also not installed on this
laptop.

## Bootstrap

`calibration/literature_defaults.yaml` lets everyone else work before these land.
Delete each block from it as the measured file replaces it — a stale duplicate is
worse than a missing one.
