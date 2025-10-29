from __future__ import annotations

"""SimulationWorld: orchestrates agents, messaging, events, and metrics.

Manages discrete ticks, broadcasts policy events, collects outputs, applies
influence updates, and logs for interpretability.
"""

from dataclasses import dataclass, field
from typing import Dict, List
import random

import networkx as nx

from .agent import Agent
from .policy_engine import PolicyEngine
from .utils.config import SimulationConfig
from .utils.logging import JSONLLogger, LogEntry


@dataclass
class SimulationWorld:
    agents: Dict[str, Agent]
    policy_engine: PolicyEngine = field(default_factory=PolicyEngine)
    tick: int = 0
    logger: JSONLLogger = field(default_factory=JSONLLogger)

    def __post_init__(self):
        random.seed(SimulationConfig().seed)

    def broadcast(self, message: str, target_groups: List[str]) -> None:
        for a in self.agents.values():
            if a.group in target_groups:
                out = a.respond(message, self.tick)
                self.logger.write(
                    LogEntry(
                        tick=self.tick,
                        agent_id=a.agent_id,
                        event="broadcast_response",
                        data={
                            "message": message,
                            "output": out["message"],
                            "belief_update": out["belief_update"],
                            "beliefs": a.internal_state.beliefs,
                            "rad_index": a.internal_state.radicalization_index,
                        },
                    )
                )

    def _apply_influence(self) -> None:
        # For each agent, gather neighbor beliefs according to trust and update
        for a in self.agents.values():
            neighbor_beliefs = {
                nid: self.agents[nid].internal_state.beliefs
                for nid in a.influence_module.trust.keys()
                if nid in self.agents
            }
            updated = a.influence_module.update_beliefs(a.internal_state.beliefs, neighbor_beliefs)
            before = dict(a.internal_state.beliefs)
            a.internal_state.beliefs = updated
            a.internal_state.radicalization_index = a.influence_module.radicalization_index(updated)
            self.logger.write(
                LogEntry(
                    tick=self.tick,
                    agent_id=a.agent_id,
                    event="influence_update",
                    data={"before": before, "after": updated},
                )
            )

    def compute_metrics(self) -> Dict[str, float]:
        # Polarization: variance of env_policy beliefs
        vals = [a.internal_state.beliefs.get("env_policy", 0.0) for a in self.agents.values()]
        mean = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mean) ** 2 for v in vals) / len(vals) if vals else 0.0
        adoption_rate = sum(1 for v in vals if v > 0.0) / len(vals) if vals else 0.0

        # Trust-weighted degree centrality (simple proxy)
        G = nx.DiGraph()
        for a in self.agents.values():
            G.add_node(a.agent_id)
        for a in self.agents.values():
            for nid, w in a.influence_module.trust.items():
                G.add_edge(a.agent_id, nid, weight=w)
        degree_centrality = sum(d for d in nx.degree_centrality(G).values()) / len(G) if len(G) > 0 else 0.0

        # Radicalization: mean radicalization index
        rad_mean = sum(a.internal_state.radicalization_index for a in self.agents.values()) / len(self.agents)

        return {
            "polarization": var,
            "adoption_rate": adoption_rate,
            "degree_centrality": degree_centrality,
            "radicalization": rad_mean,
        }

    def run(self, ticks: int | None = None) -> None:
        limit = ticks or SimulationConfig().ticks
        for t in range(limit):
            self.tick = t
            # Dispatch events
            for evt in self.policy_engine.get_events_for_tick(self.tick):
                self.broadcast(evt.message, evt.target_groups)

            # Basic peer messaging: media -> citizens, activists -> policymakers (demonstrative)
            self._peer_messaging()

            # Influence propagation
            self._apply_influence()

            # Log metrics
            metrics = self.compute_metrics()
            self.logger.write(
                LogEntry(
                    tick=self.tick,
                    agent_id="world",
                    event="metrics",
                    data=metrics,
                )
            )

    def _peer_messaging(self) -> None:
        # Simple logic: agents with group 'media' broadcast a summary to 'citizens'
        media_msgs = [
            (a.agent_id, f"Media digest at tick {self.tick}: continuing coverage of environmental policy.")
            for a in self.agents.values() if a.group == "media"
        ]
        for _, msg in media_msgs:
            self.broadcast(msg, ["citizens"])