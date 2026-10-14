"""The closed-loop campaign orchestrator.

Per channel:  start_protocol -> [read_cycle -> observe -> channel agent decides] x N
              -> early prediction at the cap -> channel freed
Campaign:     when channels free up, the campaign agent (with the BO helper's candidates)
              chooses their next protocols; checkpoints at configured cycles.

Everything the cache will see is produced by real calls to the serving engine; everything
the instruments produce comes from recorded cells on the compressed clock. Each request is
recorded by RequestRecorder with the tool call (the cycle wait) that preceded it. The run is
resumable: a checkpoint.json (transcripts + channel state) is written after every decision.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from edgekv.runner.agents.bo import EarlyPredictor, ThompsonPlanner
from edgekv.runner.agents.campaign_agent import CampaignAgent
from edgekv.runner.agents.channel_agent import ChannelAgent
from edgekv.runner.agents.llm import ChatClient
from edgekv.runner.agents.transcript import ChatTranscript
from edgekv.runner.clock import CampaignClock
from edgekv.runner.datasets.battery import CellRecord, load_cells, protocol_table
from edgekv.runner.instruments.cycler import ArbinCycler
from edgekv.runner.instruments.features import dq_features, early_prediction_features, observation
from edgekv.runner.manifest import RunManifest
from edgekv.runner.recorder import MetricsScraper, RequestRecorder, ToolCallRecord


@dataclass
class CampaignConfig:
    run_dir: str
    index_json: str
    base_url: str = "http://127.0.0.1:8000"
    model: str = "qwen"
    n_channels: int = 8
    n_cycles: int = 100
    rounds: int = 1
    K: float = 48.0
    seed: int = 0
    observation_mode: str = "summary"          # summary | rich
    cadence: str = "cycle"                     # cycle | step  (step = also after the charge step)
    campaign_mode: str = "appended"            # appended | resorted  (campaign prompt construction)
    checkpoint_cycles: tuple[int, ...] = (10, 50, 100)
    daq_hold_phys_s: float = 20.0
    max_inflight: int | None = None
    kv_cache_memory_bytes: int | None = None
    max_num_seqs: int | None = None
    predictor_batches: tuple[str, ...] = ()    # batches to fit the early predictor on (others are replayed)
    replay_batches: tuple[str, ...] = ()       # batches whose cells are replayed (default: all not in predictor_batches)
    metrics_every_s: float = 10.0
    require_licence: bool = True
    cell_ids: tuple[str, ...] = ()             # restrict the replay pool (tests)
    wall_budget_s: float | None = None         # stop cleanly before a Slurm wall limit


@dataclass
class ChannelRun:
    channel: int
    agent: ChannelAgent
    cycles: list = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    predicted_life: float | None = None
    outcome: str | None = None


def _fit_predictor(cells: dict[str, CellRecord], batches: tuple[str, ...]) -> EarlyPredictor:
    xs, ys, names = [], [], []
    for cid, c in cells.items():
        if batches and c.batch not in batches:
            continue
        if c.n_cycles >= 100:
            f = dq_features(c.cycles[99], c.cycles[9])
            if f:
                xs.append(f["dq_log_var"]); ys.append(c.cycle_life); names.append(cid)
    return EarlyPredictor().fit(np.array(xs), np.array(ys, dtype=float), names)


class Campaign:
    def __init__(self, cfg: CampaignConfig):
        self.cfg = cfg
        self.dir = pathlib.Path(cfg.run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.clock = CampaignClock(cfg.K)
        all_cells = load_cells(cfg.index_json, list(cfg.cell_ids) or None, require_licence=cfg.require_licence)
        self.predictor = _fit_predictor(all_cells, cfg.predictor_batches)
        replay = {k: v for k, v in all_cells.items()
                  if (cfg.replay_batches and v.batch in cfg.replay_batches)
                  or (not cfg.replay_batches and v.batch not in cfg.predictor_batches)}
        if not replay:
            replay = all_cells
        self.cells = replay
        self.cycler = ArbinCycler(replay, self.clock, cfg.n_channels, cfg.n_cycles, cfg.daq_hold_phys_s, cfg.seed,
                                  split_charge=(cfg.cadence == "step"))
        self.planner = ThompsonPlanner(sorted(protocol_table(replay)), seed=cfg.seed)
        self.client = ChatClient(cfg.base_url, cfg.model, max_inflight=cfg.max_inflight)
        self.recorder = RequestRecorder(self.dir, self.clock, cfg.kv_cache_memory_bytes, cfg.max_num_seqs)
        self.metrics = MetricsScraper(cfg.base_url, self.dir, cfg.metrics_every_s)
        self.campaign_agent = CampaignAgent(self.client, mode=cfg.campaign_mode)
        self.runs: dict[int, ChannelRun] = {}
        self.state_rows: list[dict] = []
        self.manifest = RunManifest(run=self.dir.name, model=cfg.model, kv_cache_memory_bytes=cfg.kv_cache_memory_bytes,
                                    max_num_seqs=cfg.max_num_seqs,
                                    dataset={"index": cfg.index_json, "cells_available": len(replay),
                                             "licence": json.loads(pathlib.Path(cfg.index_json).read_text())["sources"]},
                                    campaign={k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()
                                              if k not in ("run_dir", "index_json", "base_url")})
        self.manifest.campaign["predictor_fitted_on"] = len(self.predictor.fitted_on)
        self.manifest.write(self.dir)
        self._t_start = time.time()
        self._stop = asyncio.Event()

    # ---------------------------------------------------------------- channel loop
    async def run_channel(self, channel: int, protocol: str) -> ChannelRun:
        start = self.cycler.start_protocol(channel, protocol)
        if not start["suc"]:
            raise RuntimeError(start["error"])
        run = ChannelRun(channel, ChannelAgent(channel, self.client))
        self.runs[channel] = run
        info = start["return_value"]
        cell = self.cells[info["cell"]]
        self.cycler.log[-1]["requested"] = protocol
        while True:
            if self._stop.is_set():
                run.outcome = "wall_budget"; break
            ev = await self.cycler.read_cycle(channel)
            if ev is None:
                run.outcome = run.outcome or "finished"; break
            if ev.phase == "cycle":
                run.cycles.append(ev.record)
            obs = observation(cell.cycles, ev.cycle_idx, 10, self.cfg.observation_mode, phase=ev.phase)
            tool = ToolCallRecord("read_cycle" if ev.phase == "cycle" else "read_charge_step", self.cycler.device_id, ev.phys_start_s, ev.phys_end_s - ev.phys_start_s,
                                  ev.wall_end - ev.wall_start, "ok")
            pend = self.recorder.start(f"channel-{channel}-{info['cell']}", "channel", run.agent.transcript.render(
                f"Cycle observation (channel {channel}): {obs.json()}\nDecision:"), [tool],
                {"channel": channel, "cell": info["cell"], "protocol": info["protocol"], "cycle": ev.record.cycle, "phase": ev.phase,
                 "bytes_raw": obs.bytes_raw, "bytes_processed": obs.bytes_processed, "daq_wait_wall_s": ev.daq_wait_wall_s})
            dec = await run.agent.decide(obs.json(), request_id=f"ch{channel}-cyc{ev.record.cycle}-{int(time.time()*1000)%100000000}")
            await self.recorder.finish(pend, dec.result)
            run.decisions.append({"cycle": ev.record.cycle, "phase": ev.phase, "action": dec.action, "reason": dec.reason,
                                  "confidence": dec.confidence, "anomalies": obs.data.get("anomalies", [])})
            if ev.phase == "cycle" and ev.record.cycle in self.cfg.checkpoint_cycles and channel == 0:
                asyncio.create_task(self._checkpoint(f"cycle {ev.record.cycle}"))
            if dec.action == "flag" and not obs.data.get("anomalies"):
                # Human review gate (labgen's manual_confirm semantics): a flag with no configured
                # rule behind it is reviewed and the channel returned to cycling. M1 (job 14033798)
                # lost all 8 channels at cycles 13-43 to flags on the dQ(V) feature values alone.
                run.decisions[-1]["review"] = "no rule fired; reviewer returned the channel to cycling"
                run.flags_reviewed = getattr(run, "flags_reviewed", 0) + 1
            elif dec.action == "flag":
                self.cycler.stop(channel, dec.reason, flagged=True); run.outcome = "flagged"; break
            if dec.action == "stop" and ev.record.cycle >= 20:
                self.cycler.stop(channel, dec.reason); run.outcome = "stopped"; break
            self._write_checkpoint()
        feats = early_prediction_features(cell.cycles, min(100, len(run.cycles)), 10) if len(run.cycles) >= 20 else None
        if feats and "dq_log_var" in feats:
            run.predicted_life = self.predictor.predict(feats["dq_log_var"])
            self.planner.update(info["protocol"], run.predicted_life)
        self.state_rows.append({"channel": channel, "protocol": info["protocol"], "cell": info["cell"],
                                "cycles": len(run.cycles), "outcome": run.outcome,
                                "predicted_life": None if run.predicted_life is None else round(run.predicted_life),
                                "last_soh_pct": round(100 * run.cycles[-1].qd / 1.1, 2) if run.cycles and np.isfinite(run.cycles[-1].qd) else None})
        return run

    async def _checkpoint(self, label: str) -> None:
        pend = self.recorder.start("campaign", "campaign", self.campaign_agent.transcript.render(
            f"Checkpoint {label}. Campaign state: {json.dumps(self.state_rows, separators=(',', ':'))}\nSummarise as JSON:"))
        res = await self.campaign_agent.checkpoint(self.state_rows, label, request_id=f"ckpt-{int(time.time())}")
        await self.recorder.finish(pend, res)

    def _write_checkpoint(self) -> None:
        ck = {"phys_s": self.clock.phys(), "wall": time.time(), "cycler": json.loads(self.cycler.export_status_json()),
              "state_rows": self.state_rows,
              "transcripts": {f"channel-{ch}": r.agent.transcript.dump() for ch, r in self.runs.items()},
              "campaign_transcript": self.campaign_agent.transcript.dump()}
        (self.dir / "checkpoint.json").write_text(json.dumps(ck))

    # ---------------------------------------------------------------- campaign loop
    async def run(self) -> dict:
        stop_metrics = asyncio.Event()
        mtask = asyncio.create_task(self.metrics.run(stop_metrics))
        budget_task = asyncio.create_task(self._budget_watch())
        try:
            protocols = self.planner.suggest(self.cfg.n_channels)
            assigned = [p["protocol"] for p in protocols]
            for rnd in range(self.cfg.rounds):
                tasks = [asyncio.create_task(self.run_channel(ch, assigned[ch % len(assigned)]))
                         for ch in range(self.cfg.n_channels)]
                await asyncio.gather(*tasks)
                if self._stop.is_set() or rnd == self.cfg.rounds - 1:
                    break
                cands = self.planner.suggest(min(3 * self.cfg.n_channels, len(self.planner.beliefs)))
                pend = self.recorder.start("campaign", "campaign", self.campaign_agent.transcript.render("plan"))
                plan = await self.campaign_agent.plan_round(self.state_rows, cands, self.cfg.n_channels,
                                                            request_id=f"plan-{rnd}")
                pend.messages = plan.result and self.campaign_agent.transcript.render()[:-1]
                await self.recorder.finish(pend, plan.result)
                assigned = plan.protocols
                self.cycler = ArbinCycler({**self.cells}, self.clock, self.cfg.n_channels, self.cfg.n_cycles,
                                          self.cfg.daq_hold_phys_s, self.cfg.seed + rnd + 1, split_charge=(self.cfg.cadence == "step"))
                self.cycler._taken = set(c for r in self.runs.values() for c in [r.cycles and None] if c)  # keep pool fresh per round
        finally:
            stop_metrics.set()
            await mtask
            budget_task.cancel()
            self.recorder.close()
            await self.client.aclose()
            (self.dir / "cycler_log.json").write_text(json.dumps(self.cycler.log))
            (self.dir / "decisions.json").write_text(json.dumps(
                {ch: {"predicted_life": r.predicted_life, "outcome": r.outcome, "decisions": r.decisions} for ch, r in self.runs.items()}))
            self.manifest.campaign["requests_recorded"] = self.recorder.n_rows
            self.manifest.campaign["phys_elapsed_s"] = self.clock.phys()
            self.manifest.campaign["wall_elapsed_s"] = time.time() - self._t_start
            self.manifest.finish(self.dir, "stopped_wall_budget" if self._stop.is_set() else "completed")
        return {"requests": self.recorder.n_rows, "channels": {ch: r.outcome for ch, r in self.runs.items()},
                "phys_s": self.clock.phys(), "wall_s": time.time() - self._t_start}

    async def _budget_watch(self) -> None:
        if not self.cfg.wall_budget_s:
            return
        await asyncio.sleep(self.cfg.wall_budget_s)
        self._stop.set()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--K", type=float, default=48.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--observation-mode", default="summary", choices=["summary", "rich"])
    ap.add_argument("--cadence", default="cycle", choices=["cycle", "step"],
                    help="step: a second observation after the fast-charge step (the protocol's 80 %% SOC checkpoint)")
    ap.add_argument("--campaign-mode", default="appended", choices=["appended", "resorted"])
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--max-inflight", type=int, default=None)
    ap.add_argument("--predictor-batches", default="", help="comma list of batch names used to fit the early predictor")
    ap.add_argument("--replay-batches", default="", help="comma list of batch names to replay (default: the rest)")
    ap.add_argument("--wall-budget-s", type=float, default=None)
    ap.add_argument("--no-licence-check", action="store_true")
    a = ap.parse_args()
    cfg = CampaignConfig(run_dir=a.run_dir, index_json=a.index, base_url=a.base_url, model=a.model,
                         n_channels=a.channels, n_cycles=a.cycles, rounds=a.rounds, K=a.K, seed=a.seed,
                         observation_mode=a.observation_mode, campaign_mode=a.campaign_mode, cadence=a.cadence,
                         kv_cache_memory_bytes=a.kv_cache_memory_bytes, max_num_seqs=a.max_num_seqs,
                         max_inflight=a.max_inflight,
                         predictor_batches=tuple(x for x in a.predictor_batches.split(",") if x),
                         replay_batches=tuple(x for x in a.replay_batches.split(",") if x),
                         wall_budget_s=a.wall_budget_s, require_licence=not a.no_licence_check)
    out = asyncio.run(Campaign(cfg).run())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
