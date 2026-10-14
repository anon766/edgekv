"""An append-only chat transcript: the session's context.

Each call sends the whole transcript plus one new user turn, so prompt i+1 begins with prompt
i as a literal token prefix -- the property a prefix cache lives on. Tool results are added
as `user` turns, not `tool` turns: Qwen2.5's chat template renders tool messages differently
and would re-tokenise earlier turns, breaking the byte-stable prefix (measured, not assumed:
the recorder's prefix_len shows whether the prefix held)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class ChatTranscript:
    system: str
    messages: list[dict] = field(default_factory=list)

    def render(self, pending_user: str | None = None) -> list[dict]:
        out = [{"role": "system", "content": self.system}] + list(self.messages)
        if pending_user is not None:
            out.append({"role": "user", "content": pending_user})
        return out

    def append_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def append_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def n_turns(self) -> int:
        return len(self.messages)

    def dump(self) -> str:
        return json.dumps({"system": self.system, "messages": self.messages})

    @classmethod
    def load(cls, s: str) -> "ChatTranscript":
        d = json.loads(s)
        return cls(d["system"], d["messages"])
