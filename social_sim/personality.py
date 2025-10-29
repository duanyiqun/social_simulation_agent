from __future__ import annotations

"""Personality Engine supporting OCEAN and Schwartz human values.

Provides descriptors to inject into prompts and simple scaling hooks for
behavioral bias (e.g., tone, assertiveness).
"""

from dataclasses import dataclass
from typing import Dict, Literal


PersonalityModel = Literal["OCEAN", "Schwartz"]


@dataclass
class OCEAN:
    openness: float
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float

    def to_desc(self) -> str:
        return (
            f"O:{self.openness:.2f} C:{self.conscientiousness:.2f} "
            f"E:{self.extraversion:.2f} A:{self.agreeableness:.2f} N:{self.neuroticism:.2f}"
        )


@dataclass
class Schwartz:
    power: float
    achievement: float
    hedonism: float
    stimulation: float
    self_direction: float
    universalism: float
    benevolence: float
    tradition: float
    conformity: float
    security: float

    def to_desc(self) -> str:
        return (
            f"P:{self.power:.2f} A:{self.achievement:.2f} H:{self.hedonism:.2f} "
            f"S:{self.stimulation:.2f} SD:{self.self_direction:.2f} U:{self.universalism:.2f} "
            f"B:{self.benevolence:.2f} T:{self.tradition:.2f} C:{self.conformity:.2f} SE:{self.security:.2f}"
        )


@dataclass
class PersonalityEngine:
    model: PersonalityModel = "OCEAN"
    ocean: OCEAN | None = None
    schwartz: Schwartz | None = None

    def descriptor(self) -> str:
        if self.model == "OCEAN" and self.ocean:
            return f"OCEAN({self.ocean.to_desc()})"
        if self.model == "Schwartz" and self.schwartz:
            return f"Schwartz({self.schwartz.to_desc()})"
        return "Unknown"

    def bias_adjustments(self) -> Dict[str, float]:
        """Return simple knobs that could bias tone/behavior.

        Examples:
          - high openness -> more creativity; low agreeableness -> more confrontational.
        """
        if self.model == "OCEAN" and self.ocean:
            return {
                "creativity": self.ocean.openness,
                "assertiveness": max(0.0, 1.0 - self.ocean.agreeableness),
                "stability": max(0.0, 1.0 - self.ocean.neuroticism),
            }
        # Basic defaults for Schwartz if needed.
        if self.model == "Schwartz" and self.schwartz:
            return {
                "altruism": self.schwartz.universalism,
                "tradition_bias": self.schwartz.tradition,
                "security_bias": self.schwartz.security,
            }
        return {}