from __future__ import annotations

"""Configuration utilities for the social simulation framework.

Loads environment variables (Optionally via .env) and provides defaults for
LLM parameters, memory sizes, and logging paths.
"""

import os
from dataclasses import dataclass
from pathlib import Path

try:
    # Optional .env support
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


@dataclass
class LLMConfig:
    model_name: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))


@dataclass
class MemoryConfig:
    short_term_window: int = int(os.getenv("SHORT_TERM_WINDOW", "6"))
    long_term_k: int = int(os.getenv("LONG_TERM_TOP_K", "4"))


@dataclass
class SimulationConfig:
    logs_path: Path = Path(os.getenv("SIM_LOGS_PATH", "logs/sim_log.jsonl"))
    ticks: int = int(os.getenv("SIM_TICKS", "6"))
    seed: int = int(os.getenv("SIM_SEED", "42"))


def ensure_dirs():
    SimulationConfig().logs_path.parent.mkdir(parents=True, exist_ok=True)