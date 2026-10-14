"""One agent session per cycler channel.

Its context is the channel's whole history (system prompt, then one observation + decision
per cycle), so it accumulates the way a real agent's does; what it sees per cycle is the
processed observation from instruments/features.py, never raw samples."""
from __future__ import annotations

import json

from dataclasses import dataclass

from edgekv.runner.agents.llm import ChatClient, ChatResult
from edgekv.runner.agents.schemas import CHANNEL_DECISION
from edgekv.runner.agents.transcript import ChatTranscript

CHANNEL_SYSTEM = """You are the monitoring agent for one channel of a 48-channel lithium-ion battery cycler \
running a closed-loop fast-charging optimisation campaign (A123 APR18650M1A LFP/graphite, 1.1 Ah nominal, \
30 C chamber). Your channel cycles one cell under a fixed six-step, ten-minute fast-charging protocol: charge \
0-80 % SOC in 10 min, internal-resistance pulse test at 80 % SOC, 1C CC-CV to 3.6 V, 4C CC-CV discharge to \
2.0 V, short rests. After every cycle the acquisition host sends you a JSON observation: capacity, state of \
health, internal resistance, temperatures, charge time, and (from cycle 11 on) features of the difference \
between this cycle's discharge curve and cycle 10's, plus any anomaly flags. Decide, as JSON: "continue" \
(normal ageing), "stop" (the cell has reached end of life, or its predicted lifetime is clearly below the \
campaign's interest so the channel should be freed for another protocol), or "flag" (a safety-relevant \
anomaly; a human will review). Flag ONLY when the observation's "anomalies" list is non-empty (the \
acquisition host applies the lab's configured rules: temperature above 43 C, a single-cycle capacity drop \
over 3 %, a resistance jump over 10 %). The discharge-curve difference features (dq_var, dq_min, dq_skew, \
dq_kurt) describe normal ageing and are inputs to the lifetime prediction, never by themselves a safety \
anomaly. Be conservative about stopping before cycle 100: the campaign's early-prediction model needs \
cycles 10-100. Keep reasons short. The transcript below is this channel's full history."""


@dataclass
class ChannelDecision:
    action: str
    reason: str
    confidence: float
    result: ChatResult


class ChannelAgent:
    def __init__(self, channel: int, client: ChatClient, transcript: ChatTranscript | None = None):
        self.channel = channel
        self.client = client
        self.transcript = transcript or ChatTranscript(CHANNEL_SYSTEM)
        self.round_idx = 0

    async def decide(self, observation_json: str, request_id: str | None = None, max_tokens: int = 96) -> ChannelDecision:
        user = f"Cycle observation (channel {self.channel}): {observation_json}\nDecision:"
        messages = self.transcript.render(user)
        res = await self.client.chat(messages, json_schema=CHANNEL_DECISION, schema_name="channel_decision",
                                     max_tokens=max_tokens, request_id=request_id)
        p = res.parsed or {}
        action = p.get("action", "continue") if p.get("action") in ("continue", "stop", "flag") else "continue"
        dec = ChannelDecision(action, str(p.get("reason", res.text[:240])), float(p.get("confidence", 0.0) or 0.0), res)
        # the transcript carries the normalised decision so the prefix is byte-stable and short
        self.transcript.append_user(user)
        # The transcript carries a canonical JSON decision: the model's own (re-serialised, so a
        # repaired or whitespace-padded answer does not teach it to pad), or a neutral one. Never
        # a marker string: in smoke 14032055 the literal "unparsed" was imitated for 10 cycles.
        if res.parsed:
            canon = json.dumps({"action": action, "reason": dec.reason[:160], "confidence": round(dec.confidence, 2)})
        else:
            canon = json.dumps({"action": "continue", "reason": "no clear anomaly this cycle; keep cycling", "confidence": 0.5})
        self.transcript.append_assistant(canon)
        self.round_idx += 1
        return dec
