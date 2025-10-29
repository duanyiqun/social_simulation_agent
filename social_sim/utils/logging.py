from __future__ import annotations

"""JSONL logging utilities for interpretability and reproducibility.

Each log entry captures: time, agent, event type, prompt parts, memory recalls,
belief updates, and outputs. Logs are written as JSON lines to `logs/sim_log.jsonl`.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import SimulationConfig, ensure_dirs


@dataclass
class LogEntry:
    tick: int
    agent_id: str
    event: str
    data: Dict[str, Any]


class JSONLLogger:
    def __init__(self, log_path: Optional[Path] = None):
        ensure_dirs()
        self.path = log_path or SimulationConfig().logs_path

    def write(self, entry: LogEntry) -> None:
        line = json.dumps(asdict(entry), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")