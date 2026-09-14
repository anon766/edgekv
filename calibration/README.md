# Calibration

One file per machine. Every experiment config names the calibration file it used, and
every results file embeds that file's SHA256.

- `literature_defaults.yaml` — **BOOTSTRAP ONLY.** Numbers copied from published
  papers and vendor specs so the simulator runs before anyone has cluster access.
  Any figure built from it is watermarked `UNCALIBRATED`.
- `thinkpad_cpu_edge.yaml` — this laptop as a CPU-only edge node. Measurable locally.
- `jetson_orin.yaml`, `rtx3090.yaml`, `pace_gpu.yaml` — require GPU access (P2, W2).
- `link_profiles.yaml` — link bandwidth/RTT profiles, anchored on real `iperf3`
  measurements where we have them and `tc netem` settings elsewhere.

Produce these with `python -m edgekv.calib.<benchmark>`; do not hand-edit measured
files. Record the run in `docs/04-experiment-log.md`.
