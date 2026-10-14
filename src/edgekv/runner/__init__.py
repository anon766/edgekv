"""Executed autonomous-lab workload runner.

Turns labgen into a runner that executes a real model (vLLM) against a closed-loop lab
campaign whose instruments are emulated from RECORDED data with RECORDED timing, records
every request at token level, and converts the recording into the simulator's event format
so the analytical model can be checked against a measurement on matched configurations.

Layout (see the plan in docs/17-runner-plan.md once written):
  clock        CampaignClock: one global time-compression factor K
  manifest     RunManifest: everything a run must record about itself
  datasets/    recorded instrument data (battery cycler first)
  instruments/ replay-backed instruments and the observation pipeline
  protocol/    UniLabOS-shaped device graph, action registry, executors
  agents/      the LLM agents (vLLM chat endpoint, structured outputs, transcripts)
  recorder     per-request and per-metric recording
  campaign     the orchestrator
  to_schema / convert   recorder -> traces.schema -> sim.engine events
  replay       open-loop replay of a recorded trace against a serving engine
  linkproxy    userspace link emulation (token bucket + delay), with a self-test
"""
