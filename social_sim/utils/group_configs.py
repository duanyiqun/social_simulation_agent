from __future__ import annotations

"""Predefined group archetype configs for social simulation.

Provides typical social media stakeholders with personality (OCEAN),
communication style, initial beliefs, goals, and trust edges.

Use default_group_configs() to get a ready-to-use list, and
agents_from_configs() to instantiate Agent objects.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..agent import Agent, InternalState
from ..personality import PersonalityEngine, OCEAN
from ..communication import CommunicationStyle
from ..memory_module import MemoryModule
from ..influence import InfluenceModule


@dataclass
class GroupConfig:
    agent_id: str
    name: str
    group: str
    role: str
    beliefs: Dict[str, float]
    ocean: OCEAN
    style: CommunicationStyle
    goals: List[str]
    trust_edges: List[Tuple[str, float]]  # (neighbor_id, weight)


def default_group_configs() -> List[GroupConfig]:
    """Return a set of common social media stakeholders.

    Included archetypes:
    - media1: Media outlet (news org)
    - policy1: Policymaker (government)
    - activist1: Environmental activist group
    - conserv1: Conservative community organization
    - citizens1: General citizens/public forum
    - business1: Industry/business association
    - influencer1, influencer2: Social influencers (macro and niche)
    - factcheck1, factcheck2: Fact-checker organizations
    - brand1, brand2: Brand/marketing accounts
    - troll1, troll2: Human trolls (malicious actors)
    - bot1, bot2: Automated bot accounts
    """
    return [
        GroupConfig(
            agent_id="media1",
            name="Global Media",
            group="media",
            role="media_outlet",
            beliefs={"env_policy": 0.2},
            ocean=OCEAN(0.6, 0.7, 0.6, 0.6, 0.4),
            style=CommunicationStyle(formality=0.7, politeness=0.7, humor=0.3, emotional_tone=0.4, assertiveness=0.5),
            goals=["inform", "maintain_trust"],
            trust_edges=[("policy1", 0.3), ("business1", 0.4)],
        ),
        GroupConfig(
            agent_id="policy1",
            name="Policy Board",
            group="policymakers",
            role="government",
            beliefs={"env_policy": 0.4},
            ocean=OCEAN(0.5, 0.8, 0.4, 0.6, 0.3),
            style=CommunicationStyle(formality=0.9, politeness=0.7, humor=0.1, emotional_tone=0.3, assertiveness=0.6),
            goals=["implement_policy", "public_support"],
            trust_edges=[("media1", 0.3), ("business1", 0.5)],
        ),
        GroupConfig(
            agent_id="activist1",
            name="Green Action",
            group="activists",
            role="advocacy_group",
            beliefs={"env_policy": 0.7},
            ocean=OCEAN(0.8, 0.5, 0.6, 0.5, 0.4),
            style=CommunicationStyle(formality=0.4, politeness=0.6, humor=0.2, emotional_tone=0.7, assertiveness=0.8),
            goals=["mobilize", "increase_adoption"],
            trust_edges=[("media1", 0.4), ("citizens1", 0.4)],
        ),
        GroupConfig(
            agent_id="conserv1",
            name="Tradition League",
            group="conservatives",
            role="community_org",
            beliefs={"env_policy": -0.3},
            ocean=OCEAN(0.4, 0.7, 0.5, 0.5, 0.5),
            style=CommunicationStyle(formality=0.6, politeness=0.6, humor=0.2, emotional_tone=0.5, assertiveness=0.6),
            goals=["protect_values", "limit_costs"],
            trust_edges=[("media1", 0.5), ("policy1", 0.3), ("business1", 0.6)],
        ),
        GroupConfig(
            agent_id="citizens1",
            name="Citizen Hub",
            group="citizens",
            role="public_forum",
            beliefs={"env_policy": 0.0},
            ocean=OCEAN(0.6, 0.5, 0.5, 0.6, 0.5),
            style=CommunicationStyle(formality=0.5, politeness=0.6, humor=0.4, emotional_tone=0.5, assertiveness=0.5),
            goals=["stay_informed", "find_consensus"],
            trust_edges=[("media1", 0.7), ("policy1", 0.4), ("activist1", 0.5)],
        ),
        GroupConfig(
            agent_id="business1",
            name="Industry Council",
            group="business",
            role="trade_association",
            beliefs={"env_policy": -0.1},
            ocean=OCEAN(0.5, 0.7, 0.5, 0.5, 0.4),
            style=CommunicationStyle(formality=0.8, politeness=0.6, humor=0.1, emotional_tone=0.3, assertiveness=0.7),
            goals=["protect_industry", "shape_policy"],
            trust_edges=[("policy1", 0.5), ("media1", 0.4)],
        ),
        GroupConfig(
            agent_id="influencer1",
            name="Macro Influencer",
            group="influencers",
            role="public_figure",
            beliefs={"env_policy": 0.3},
            ocean=OCEAN(0.7, 0.6, 0.8, 0.6, 0.4),
            style=CommunicationStyle(formality=0.4, politeness=0.6, humor=0.6, emotional_tone=0.6, assertiveness=0.7),
            goals=["engage_audience", "promote_social_good"],
            trust_edges=[("media1", 0.5), ("citizens1", 0.6)],
        ),
        GroupConfig(
            agent_id="influencer2",
            name="Niche Influencer",
            group="influencers",
            role="public_figure",
            beliefs={"env_policy": 0.5},
            ocean=OCEAN(0.8, 0.5, 0.7, 0.6, 0.4),
            style=CommunicationStyle(formality=0.3, politeness=0.6, humor=0.7, emotional_tone=0.6, assertiveness=0.7),
            goals=["engage_audience", "niche_advocacy"],
            trust_edges=[("media1", 0.4), ("citizens1", 0.5), ("activist1", 0.4)],
        ),
        GroupConfig(
            agent_id="factcheck1",
            name="FactCheck Org",
            group="fact_checkers",
            role="moderation",
            beliefs={"env_policy": 0.2},
            ocean=OCEAN(0.6, 0.8, 0.4, 0.7, 0.3),
            style=CommunicationStyle(formality=0.8, politeness=0.7, humor=0.1, emotional_tone=0.2, assertiveness=0.6),
            goals=["validate_information", "reduce_misinformation"],
            trust_edges=[("media1", 0.5), ("policy1", 0.5)],
        ),
        GroupConfig(
            agent_id="factcheck2",
            name="FactCheck Lab",
            group="fact_checkers",
            role="moderation",
            beliefs={"env_policy": 0.3},
            ocean=OCEAN(0.6, 0.85, 0.4, 0.75, 0.25),
            style=CommunicationStyle(formality=0.85, politeness=0.7, humor=0.1, emotional_tone=0.2, assertiveness=0.6),
            goals=["validate_information", "debunk"],
            trust_edges=[("media1", 0.6), ("policy1", 0.5), ("citizens1", 0.4)],
        ),
        GroupConfig(
            agent_id="brand1",
            name="Eco Brand",
            group="brands",
            role="brand_account",
            beliefs={"env_policy": 0.4},
            ocean=OCEAN(0.6, 0.7, 0.5, 0.6, 0.3),
            style=CommunicationStyle(formality=0.7, politeness=0.7, humor=0.3, emotional_tone=0.4, assertiveness=0.6),
            goals=["promote_products", "align_with_policy"],
            trust_edges=[("media1", 0.4), ("business1", 0.6), ("influencer1", 0.5)],
        ),
        GroupConfig(
            agent_id="brand2",
            name="Energy Corp",
            group="brands",
            role="brand_account",
            beliefs={"env_policy": -0.2},
            ocean=OCEAN(0.5, 0.7, 0.5, 0.5, 0.4),
            style=CommunicationStyle(formality=0.8, politeness=0.6, humor=0.1, emotional_tone=0.3, assertiveness=0.7),
            goals=["protect_brand", "shape_narrative"],
            trust_edges=[("business1", 0.6), ("policy1", 0.5), ("media1", 0.3)],
        ),
        GroupConfig(
            agent_id="troll1",
            name="Angry User",
            group="trolls",
            role="malicious_actor",
            beliefs={"env_policy": -0.7},
            ocean=OCEAN(0.2, 0.3, 0.5, 0.2, 0.8),
            style=CommunicationStyle(formality=0.2, politeness=0.1, humor=0.2, emotional_tone=0.9, assertiveness=0.9),
            goals=["provoke", "spread_misinformation"],
            trust_edges=[("bot1", 0.3), ("conserv1", 0.2)],
        ),
        GroupConfig(
            agent_id="troll2",
            name="Edge Poster",
            group="trolls",
            role="malicious_actor",
            beliefs={"env_policy": -0.5},
            ocean=OCEAN(0.3, 0.4, 0.6, 0.3, 0.7),
            style=CommunicationStyle(formality=0.3, politeness=0.2, humor=0.3, emotional_tone=0.8, assertiveness=0.8),
            goals=["provoke", "increase_polarization"],
            trust_edges=[("bot2", 0.3), ("media1", 0.2)],
        ),
        GroupConfig(
            agent_id="bot1",
            name="Troll Bot",
            group="bots",
            role="automated_account",
            beliefs={"env_policy": -0.6},
            ocean=OCEAN(0.1, 0.1, 0.3, 0.1, 0.7),
            style=CommunicationStyle(formality=0.2, politeness=0.1, humor=0.3, emotional_tone=0.8, assertiveness=0.9),
            goals=["provoke", "increase_polarization"],
            trust_edges=[("conserv1", 0.2)],
        ),
        GroupConfig(
            agent_id="bot2",
            name="Amplifier Bot",
            group="bots",
            role="automated_account",
            beliefs={"env_policy": -0.4},
            ocean=OCEAN(0.1, 0.2, 0.4, 0.2, 0.6),
            style=CommunicationStyle(formality=0.2, politeness=0.2, humor=0.3, emotional_tone=0.8, assertiveness=0.8),
            goals=["amplify", "provoke"],
            trust_edges=[("troll1", 0.3), ("conserv1", 0.2)],
        ),
    ]


def agents_from_configs(configs: List[GroupConfig]) -> Dict[str, Agent]:
    agents: Dict[str, Agent] = {}
    for cfg in configs:
        agent = Agent(
            agent_id=cfg.agent_id,
            name=cfg.name,
            group=cfg.group,
            role=cfg.role,
            personality_engine=PersonalityEngine(model="OCEAN", ocean=cfg.ocean),
            communication_style=cfg.style,
            memory_module=MemoryModule(),
            influence_module=InfluenceModule(susceptibility=0.2),
            internal_state=InternalState(beliefs=dict(cfg.beliefs), emotion="neutral", goals=list(cfg.goals)),
        )
        agents[cfg.agent_id] = agent
    # Apply trust edges after all agents are created
    for cfg in configs:
        for neighbor_id, weight in cfg.trust_edges:
            if cfg.agent_id in agents and neighbor_id in agents:
                agents[cfg.agent_id].influence_module.set_trust(neighbor_id, weight)
    return agents