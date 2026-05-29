from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from models import AgentResult


@dataclass(slots=True)
class JsonStorage:
    file_path: Path

    @classmethod
    def from_env(cls) -> JsonStorage:
        path_value = os.getenv("RESULT_FILE_PATH", "outputs/agent_result.json")
        return cls(file_path=Path(path_value))

    def save(self, result: AgentResult) -> Path:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.file_path.with_name(f"{self.file_path.name}.tmp")

        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(result.to_dict(), file, ensure_ascii=False, indent=2)

        temp_path.replace(self.file_path)
        return self.file_path