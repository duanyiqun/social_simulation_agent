from __future__ import annotations

"""Influence Module: trust matrix and belief update dynamics (DeGroot-like).

Allows per-neighbor trust weights and susceptibility coefficient. Tracks a
simple radicalization index based on belief extremity.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class InfluenceModule:
    susceptibility: float = 0.2  # alpha in update formula
    trust: Dict[str, float] = field(default_factory=dict)  # trust[i] for neighbor id

    def set_trust(self, neighbor_id: str, weight: float) -> None:
        self.trust[neighbor_id] = max(0.0, min(1.0, weight))

    def update_beliefs(self, self_beliefs: Dict[str, float], neighbor_beliefs: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Update beliefs via weighted averaging based on trust.

        neighbor_beliefs: mapping of neighbor_id -> beliefs dict.
        """
        updated = dict(self_beliefs)
        for nid, nb in neighbor_beliefs.items():
            w = self.trust.get(nid, 0.0)
            if w <= 0:
                continue
            for issue, val in nb.items():
                si = updated.get(issue, 0.0)
                delta = self.susceptibility * w * (val - si)
                updated[issue] = max(-1.0, min(1.0, si + delta))
        return updated

    @staticmethod
    def radicalization_index(beliefs: Dict[str, float]) -> float:
        # mean absolute belief as simple extremity proxy
        if not beliefs:
            return 0.0
        return sum(abs(v) for v in beliefs.values()) / len(beliefs)