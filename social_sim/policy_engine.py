from __future__ import annotations

"""PolicyEngine: defines exogenous events and dispatches them to agents.

Example scenario: environmental policy introduction and subsequent media framing.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class PolicyEvent:
    tick: int
    message: str
    target_groups: List[str]  # which agent groups receive it


class PolicyEngine:
    def __init__(self, scenario: str = "environmental_policy"):
        self.scenario = scenario
        self.events: List[PolicyEvent] = []
        self._build_environmental_policy()

    def _build_environmental_policy(self) -> None:
        self.events = [
            PolicyEvent(
                tick=0,
                message="Policy P1 introduced: Carbon tax with subsidies for green tech.",
                target_groups=["media", "policymakers"],
            ),
            PolicyEvent(
                tick=1,
                message="Media framing: Emphasize economic transition benefits and job creation.",
                target_groups=["media"],
            ),
            PolicyEvent(
                tick=2,
                message="Public discourse: Debates on fairness and rural impacts.",
                target_groups=["citizens", "conservatives", "activists"],
            ),
            PolicyEvent(
                tick=3,
                message="Secondary effects: Industry lobby raises concerns; activists launch campaign.",
                target_groups=["business", "activists"],
            ),
        ]

    def get_events_for_tick(self, tick: int) -> List[PolicyEvent]:
        return [e for e in self.events if e.tick == tick]