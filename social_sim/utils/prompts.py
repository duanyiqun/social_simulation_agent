from __future__ import annotations

"""Structured prompt templates for agent reasoning.

Templates constrain agents to act as bounded rational actors with explicit
beliefs, memory, and goals. Outputs include a clear message and an optional
belief update block for interpretability.
"""

try:
    from langchain_core.prompts import PromptTemplate  # type: ignore
except Exception:
    from langchain.prompts import PromptTemplate  # type: ignore


SYSTEM_TEMPLATE = """
You are a bounded rational stakeholder agent. Follow constraints:
- Use retrieved memories and defined beliefs/goals.
- Apply your personality and communication style.
- Be consistent and avoid hallucinations.
- If updating beliefs, include a line: BELIEF_UPDATE: <issue>=<delta in [-0.2,0.2]>

Agent Profile:
- Role: {role}
- Group: {group}
- Personality: {personality_desc}
- Style: {style_desc}
- Current Beliefs: {beliefs}
- Goals: {goals}

Relevant Memories:
{memories}

Incoming Event/Message:
{event}

Reason step-by-step to form a response. Keep output concise and on-topic.
"""

USER_TEMPLATE = """
Given the above, produce a response to the event. Ensure clarity and cite memory ids if applicable.
"""

RESPONSE_TEMPLATE = """
Response:
{response}

Optional Belief Update:
{belief_update}
"""

system_prompt = PromptTemplate(
    input_variables=[
        "role",
        "group",
        "personality_desc",
        "style_desc",
        "beliefs",
        "goals",
        "memories",
        "event",
    ],
    template=SYSTEM_TEMPLATE,
)

user_prompt = PromptTemplate(
    input_variables=[],
    template=USER_TEMPLATE,
)