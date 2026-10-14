"""UniLabOS-shaped device graph (original code, interface-compatible).

UniLabOS describes a laboratory as a graph JSON: `nodes` of {id, type ("device" |
"container" | ...), class (registry key), parent, config, data} and `links` of {source,
target, type, port}. Workstations are devices whose config lists `protocol_type`. We load
and write exactly that shape so a graph authored for UniLabOS loads here and ours would load
there (pinned to Uni-Lab-OS 0.11.3 @ b7b5258, `docs/user_guide/graph_files.md`).
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GraphNode:
    id: str
    type: str
    cls: str | None = None
    parent: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    children: list[str] = field(default_factory=list)
    name: str | None = None

    def to_json(self) -> dict[str, Any]:
        d = {"id": self.id, "type": self.type, "class": self.cls, "parent": self.parent,
             "config": self.config, "data": self.data}
        if self.children:
            d["children"] = self.children
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "GraphNode":
        return cls(id=d["id"], type=d.get("type", "device"), cls=d.get("class"), parent=d.get("parent"),
                   config=d.get("config") or {}, data=d.get("data") or {}, children=d.get("children") or [],
                   name=d.get("name"))


@dataclass
class GraphLink:
    source: str
    target: str
    type: str = "fluid"
    port: Any = None

    def to_json(self) -> dict[str, Any]:
        d = {"source": self.source, "target": self.target, "type": self.type}
        if self.port is not None:
            d["port"] = self.port
        return d


@dataclass
class LabGraph:
    nodes: list[GraphNode]
    links: list[GraphLink] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "LabGraph":
        doc = json.loads(pathlib.Path(path).read_text())
        return cls([GraphNode.from_json(n) for n in doc["nodes"]],
                   [GraphLink(l["source"], l["target"], l.get("type", "fluid"), l.get("port")) for l in doc.get("links", [])])

    def dump(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(
            {"nodes": [n.to_json() for n in self.nodes], "links": [l.to_json() for l in self.links]}, indent=1))

    def node(self, node_id: str) -> GraphNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def devices(self) -> list[GraphNode]:
        return [n for n in self.nodes if n.type == "device"]

    def children(self, node_id: str) -> list[GraphNode]:
        return [n for n in self.nodes if n.parent == node_id]

    def workstations(self) -> list[GraphNode]:
        return [n for n in self.nodes if n.cls == "workstation" or "protocol_type" in n.config]


def battery_campaign_graph(n_channels: int = 48, device_id: str = "cycler_1") -> LabGraph:
    """The battery CLO lab: one workstation, one cycler device with N channel containers,
    one environmental chamber, one acquisition host, one planner. Shape mirrors UniLabOS's
    `comprehensive_station.json` (workstation parent, devices and containers as children)."""
    nodes = [
        GraphNode("BatteryStation", "device", "workstation", None,
                  {"protocol_type": ["StartProtocol", "ReadCycle", "StopChannel", "FlagChannel", "PlanRound"]},
                  children=[device_id, "chamber_1", "daq_host_1", "campaign_planner"]),
        GraphNode(device_id, "device", "battery_cycler.replay", "BatteryStation",
                  {"n_channels": n_channels, "max_cycles": 100, "vendor_model": "Arbin LBT (48 ch) / Neware BTS (720 ch) interface",
                   "data_source": "recorded cells (MATR batches)"},
                  children=[f"{device_id}_ch{c}" for c in range(n_channels)]),
        GraphNode("chamber_1", "device", "environmental_chamber.fixed", "BatteryStation", {"temperature_c": 30.0}),
        GraphNode("daq_host_1", "device", "acquisition_host.shared", "BatteryStation", {"hold_s_per_cycle": 20.0}),
        GraphNode("campaign_planner", "device", "planner.llm", "BatteryStation", {"role": "campaign"}),
    ]
    for c in range(n_channels):
        nodes.append(GraphNode(f"{device_id}_ch{c}", "container", "cell_slot", device_id, {"channel": c}))
    links = [GraphLink(f"{device_id}_ch{c}", "daq_host_1", "data") for c in range(n_channels)]
    return LabGraph(nodes, links)
