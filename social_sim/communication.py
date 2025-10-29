from __future__ import annotations

"""Communication style model controlling expression attributes.

Attributes include formality, politeness, humor, emotional tone, and assertiveness.
Produces a concise style descriptor for prompt conditioning.
"""

from dataclasses import dataclass


@dataclass
class CommunicationStyle:
    formality: float = 0.6
    politeness: float = 0.6
    humor: float = 0.2
    emotional_tone: float = 0.5
    assertiveness: float = 0.5

    def descriptor(self) -> str:
        return (
            f"formality={self.formality:.2f}, politeness={self.politeness:.2f}, "
            f"humor={self.humor:.2f}, emotion={self.emotional_tone:.2f}, "
            f"assertiveness={self.assertiveness:.2f}"
        )