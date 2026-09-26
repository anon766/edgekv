"""A small protocol/action graph, in the spirit of UniLabOS's WorkflowGraph
(third_party/Uni-Lab-OS/unilabos/workflow/common.py) -- original code, not a port.

Each node is one lab action tied to a device role (or a human gate), with edges
recording which actions must finish before another can start. This is deliberately
much smaller than UniLabOS's real graph (which also carries data-flow ports like
`sources_out`); we only need control-flow ordering plus a device binding for a
labgen trace generator and for an agent to choose among ready actions.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ActionNode:
    node_id: str
    description: str
    device_role: str | None  # a key into the device pool; None => a HumanGate node
    depends_on: list[str] = field(default_factory=list)
    risky: bool = False  # requires Safety-Checker approval before it may run


@dataclass
class ProtocolGraph:
    name: str
    nodes: dict[str, ActionNode]

    def ready_nodes(self, completed: set[str]) -> list[ActionNode]:
        """Nodes whose dependencies are all satisfied and that haven't run yet."""
        return [
            n for n in self.nodes.values()
            if n.node_id not in completed
            and all(dep in completed for dep in n.depends_on)
        ]

    def is_done(self, completed: set[str]) -> bool:
        return completed >= self.nodes.keys()


def grignard_workup_protocol() -> ProtocolGraph:
    """A Grignard-reaction workup, modeled on the reagents (dichloromethane, acetone,
    ammonium chloride) found in third_party/Uni-Lab-OS's real example config
    (unilabos/test/experiments/Grignard_flow_batchreact_single_pumpvalve.json).
    Structure (not the source file itself) is original: quench -> extract -> dry
    -> filter -> human sign-off, with the two extraction transfers independent of
    each other so an agent has a real choice of which to run first."""
    nodes = {
        "quench": ActionNode(
            "quench", "Quench reaction with saturated NH4Cl(aq)",
            device_role="liquid_handler", risky=True,
        ),
        "extract_dcm": ActionNode(
            "extract_dcm", "Extract product into dichloromethane (DCM)",
            device_role="liquid_handler", depends_on=["quench"], risky=True,
        ),
        "wash_acetone": ActionNode(
            "wash_acetone", "Wash organic layer with acetone",
            device_role="liquid_handler", depends_on=["quench"],
        ),
        "heatchill": ActionNode(
            "heatchill", "Heat/chill to drive extraction equilibrium",
            device_role="heatchill", depends_on=["extract_dcm", "wash_acetone"], risky=True,
        ),
        "filter": ActionNode(
            "filter", "Filter precipitated salts from the organic layer",
            device_role="filter_station", depends_on=["heatchill"],
        ),
        "dry": ActionNode(
            "dry", "Dry the filtered product",
            device_role="dryer", depends_on=["filter"],
        ),
        "human_signoff": ActionNode(
            "human_signoff", "Chemist confirms product appearance before storage",
            device_role=None, depends_on=["dry"],
        ),
    }
    return ProtocolGraph("grignard_workup", nodes)
