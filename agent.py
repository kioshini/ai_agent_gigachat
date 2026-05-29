from __future__ import annotations

import logging
from dataclasses import dataclass

from llm_client import LLMClient
from models import AgentResult
from storage import JsonStorage


@dataclass(slots=True)
class TaskAgent:
    llm_client: LLMClient
    storage: JsonStorage
    logger: logging.Logger

    def run(self, task: str) -> AgentResult:
        clean_task = task.strip()
        if not clean_task:
            raise ValueError("Task must not be empty.")

        self.logger.info("Task received")
        result = self.llm_client.generate_analysis(clean_task)
        self.logger.info("Analysis finished. Complexity=%s", result.complexity)

        saved_path = self.storage.save(result)
        self.logger.info("Result saved to %s", saved_path)

        return result