"""Action registry in UniLabOS's registry style (action_value_mappings: goal / feedback /
result / schema), loaded from data/runner/registry_battery.yaml. `resource_typed` marks
actions that in UniLabOS take a `Resource` goal field and therefore need its cloud material
service; those are refused by the host adapter."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import yaml

REGISTRY_PATH = pathlib.Path(__file__).resolve().parent / "registry_battery.yaml"


@dataclass
class ActionSpec:
    name: str
    type: str = "UniLabJsonCommand"
    goal: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    schema: dict[str, Any] = field(default_factory=dict)
    resource_typed: bool = False
    description: str = ""


def load_registry(path: str | pathlib.Path = REGISTRY_PATH) -> dict[str, dict[str, ActionSpec]]:
    doc = yaml.safe_load(pathlib.Path(path).read_text())
    out: dict[str, dict[str, ActionSpec]] = {}
    for dev_cls, entry in doc.items():
        acts = {}
        for name, a in (entry.get("class", {}).get("action_value_mappings") or {}).items():
            acts[name] = ActionSpec(name=name, type=a.get("type", "UniLabJsonCommand"), goal=a.get("goal") or {},
                                    feedback=a.get("feedback") or {}, result=a.get("result") or {},
                                    schema=a.get("schema") or {}, resource_typed=bool(a.get("resource_typed", False)),
                                    description=a.get("description", ""))
        out[dev_cls] = acts
    return out
