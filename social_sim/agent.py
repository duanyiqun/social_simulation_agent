from __future__ import annotations

"""Agent class aggregating personality, memory, influence, style, and state.

Implements the per-interaction cognitive loop:
1) Perception: store event/message in memory
2) Retrieval: fetch relevant long-term memories
3) Conditioning: personality and style
4) Prompt assembly: structured templates
5) LLM reasoning: using LangChain OpenAI LLMChain
6) Output + Update: beliefs, memory, radicalization index
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import re
import os

try:
    from langchain.llms import OpenAI  # type: ignore
except Exception:
    from langchain_community.llms import OpenAI  # type: ignore

# Modern LangChain v1 favors direct LLM invocation over LLMChain.

from .personality import PersonalityEngine
from .communication import CommunicationStyle
from .memory_module import MemoryModule, MemoryEntry
from .influence import InfluenceModule
from .utils.prompts import system_prompt, user_prompt
from .utils.config import LLMConfig, MemoryConfig


@dataclass
class InternalState:
    beliefs: Dict[str, float]
    emotion: str = "neutral"
    goals: List[str] = field(default_factory=list)
    radicalization_index: float = 0.0
    causal_links: List[str] = field(default_factory=list)


@dataclass
class Agent:
    agent_id: str
    name: str
    group: str
    role: str
    personality_engine: PersonalityEngine
    communication_style: CommunicationStyle
    memory_module: MemoryModule
    influence_module: InfluenceModule
    internal_state: InternalState

    def _build_llm(self) -> object:
        llm_cfg = LLMConfig()
        api_key = os.getenv("OPENAI_API_KEY", "")
        if api_key:
            llm = OpenAI(
                temperature=llm_cfg.temperature,
                max_tokens=llm_cfg.max_tokens,
                model_name=llm_cfg.model_name,
            )
            return llm
        # Offline dummy LLM to allow testing without API key
        class DummyLLM:
            def invoke(self, prompt_text: str) -> str:
                # Produce a concise, deterministic stub based on beliefs
                return "Response: (offline) acknowledging event and maintaining current stance."
        return DummyLLM()

    def perceive(self, message: str, tick: int) -> None:
        self.memory_module.add_message(role="system", content=message)
        self.memory_module.add_entry(
            MemoryEntry(description=message, timestamp=tick, importance_score=0.5)
        )

    def _assemble_prompt(self, event: str) -> Dict[str, str]:
        memories = self.memory_module.retrieve_memories(event)
        mem_text = "\n".join(
            [f"- {i}: {m['content']}" for i, m in enumerate(memories, start=1)]
        ) or "(none)"
        return {
            "role": self.role,
            "group": self.group,
            "personality_desc": self.personality_engine.descriptor(),
            "style_desc": self.communication_style.descriptor(),
            "beliefs": str(self.internal_state.beliefs),
            "goals": ", ".join(self.internal_state.goals) or "(none)",
            "memories": mem_text,
            "event": event,
        }

    def respond(self, event: str, tick: int) -> Dict[str, str]:
        """Run the agent's cognitive loop and return structured output.

        Returns dict with keys: message, belief_update (optional), trace
        """
        # 1) Perception
        self.perceive(event, tick)

        # 2-4) Retrieval and prompt conditioning
        inputs = self._assemble_prompt(event)
        llm = self._build_llm()

        # 5) LLM Reasoning (single prompt composition)
        prompt_text = system_prompt.format(**inputs) + "\n\n" + user_prompt.template
        message = llm.invoke(prompt_text).strip()
        belief_update_line = self._extract_belief_update(message)

        # 6) Post-Processing: belief/state update
        if belief_update_line:
            issue, delta = belief_update_line
            old = self.internal_state.beliefs.get(issue, 0.0)
            new_val = max(-1.0, min(1.0, old + delta))
            self.internal_state.beliefs[issue] = new_val
            self.internal_state.causal_links.append(
                f"tick {tick}: belief[{issue}] {old:.2f} -> {new_val:.2f} via response"
            )

        self.internal_state.radicalization_index = self.influence_module.radicalization_index(
            self.internal_state.beliefs
        )

        # Record short-term conversation
        self.memory_module.add_message(role="assistant", content=message)

        return {
            "message": message,
            "belief_update": str(belief_update_line) if belief_update_line else "",
            "trace": "structured",
        }

    @staticmethod
    def _extract_belief_update(text: str) -> Optional[tuple[str, float]]:
        match = re.search(r"BELIEF_UPDATE:\s*(\w+)\s*=\s*(-?\d+\.?\d*)", text)
        if match:
            issue = match.group(1)
            delta = float(match.group(2))
            # clamp delta to [-0.2, 0.2]
            delta = max(-0.2, min(0.2, delta))
            return issue, delta
        return None