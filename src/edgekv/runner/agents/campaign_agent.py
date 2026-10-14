"""The campaign agent: one long-lived session that is consulted when channels free up (hours
apart) and at checkpoints. Its prompt carries a structured JSON state of every channel (the
A-Lab GPSS pattern: structured rows, clustered, ~tens of thousands of tokens), so it is the
'large shared prefix reused after a long gap' workload. Two prompt-building modes:
  appended  - state rows in channel/cycle order (prefix stable across calls)
  resorted  - rows re-sorted by predicted life (prefix churn)  [challenging condition]"""
from __future__ import annotations

import json
from dataclasses import dataclass

from edgekv.runner.agents.llm import ChatClient, ChatResult
from edgekv.runner.agents.schemas import CHECKPOINT_NOTE, ROUND_PLAN
from edgekv.runner.agents.transcript import ChatTranscript

CAMPAIGN_SYSTEM = """You are the campaign planner for a closed-loop fast-charging optimisation of lithium-ion \
batteries (A123 APR18650M1A LFP/graphite). A 48-channel cycler tests six-step, ten-minute fast-charging \
protocols; each cell runs 100 cycles (~4 days) and an early-prediction model then estimates its cycle life \
from the cycle 10-to-100 discharge-curve features. A Bayesian-optimisation helper keeps a belief per protocol \
and proposes candidates with sampled lifetimes. When channels free up you choose which protocols they run \
next, balancing exploration of uncertain protocols against exploitation of promising ones, and you may only \
choose protocols from the candidate list you are given (those exist in the testable space). At checkpoints \
you summarise the campaign state. Answer in the requested JSON only. The transcript is the campaign's history."""


@dataclass
class RoundPlan:
    protocols: list[str]
    justification: str
    result: ChatResult


class CampaignAgent:
    def __init__(self, client: ChatClient, transcript: ChatTranscript | None = None, mode: str = "appended"):
        self.client = client
        self.transcript = transcript or ChatTranscript(CAMPAIGN_SYSTEM)
        self.mode = mode
        self.round_idx = 0

    def _state_block(self, state_rows: list[dict]) -> str:
        rows = list(state_rows)
        if self.mode == "resorted":
            rows.sort(key=lambda r: -(r.get("predicted_life") or 0))
        return json.dumps(rows, separators=(",", ":"))

    async def plan_round(self, state_rows: list[dict], candidates: list[dict], n: int,
                         request_id: str | None = None) -> RoundPlan:
        user = (f"Campaign state ({len(state_rows)} channel records): {self._state_block(state_rows)}\n"
                f"BO candidates (sampled lifetimes): {json.dumps(candidates, separators=(',', ':'))}\n"
                f"Choose {n} protocols for the freed channels (repeats allowed). JSON:")
        res = await self.client.chat(self.transcript.render(user), json_schema=ROUND_PLAN, schema_name="round_plan",
                                     max_tokens=400, request_id=request_id)
        p = res.parsed or {}
        allowed = {c["protocol"] for c in candidates}
        chosen = [x for x in (p.get("protocols") or []) if x in allowed][:n]
        if len(chosen) < n:                       # fill from the BO order; log that the agent under-filled
            for c in candidates:
                if len(chosen) >= n:
                    break
                chosen.append(c["protocol"])
        self.transcript.append_user(user)
        self.transcript.append_assistant(res.text if res.parsed else json.dumps({"protocols": chosen, "justification": "unparsed"}))
        self.round_idx += 1
        return RoundPlan(chosen, str(p.get("justification", "")), res)

    async def checkpoint(self, state_rows: list[dict], label: str, request_id: str | None = None) -> ChatResult:
        user = f"Checkpoint {label}. Campaign state: {self._state_block(state_rows)}\nSummarise as JSON:"
        res = await self.client.chat(self.transcript.render(user), json_schema=CHECKPOINT_NOTE, schema_name="checkpoint",
                                     max_tokens=300, request_id=request_id)
        self.transcript.append_user(user)
        self.transcript.append_assistant(res.text if res.parsed else '{"summary":"unparsed","channels_of_concern":[]}')
        self.round_idx += 1
        return res
