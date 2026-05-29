from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from gigachat import GigaChat
from gigachat.exceptions import GigaChatException

from models import AgentResult


class LLMClientError(RuntimeError):
    pass


class LLMResponseError(LLMClientError):
    pass


class LLMClient(ABC):
    @abstractmethod
    def generate_analysis(self, task: str) -> AgentResult:
        raise NotImplementedError


SYSTEM_PROMPT = (
    "You are a senior Python assistant for a Python project. "
    "Return only valid JSON and keep the answer practical and concise."
)


@dataclass(slots=True)
class GigaChatClient(LLMClient):
    credentials: str
    model: str = "GigaChat-2-Max"

    def __post_init__(self) -> None:
        self._client = GigaChat(
            credentials=self.credentials,
            verify_ssl_certs=False,
        )

    @classmethod
    def from_env(cls) -> GigaChatClient:
        credentials = os.getenv("GIGACHAT_CREDENTIALS")

        if not credentials:
            raise ValueError("GIGACHAT_CREDENTIALS is not set.")

        model = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")

        return cls(
            credentials=credentials,
            model=model,
        )

    def generate_analysis(self, task: str) -> AgentResult:
        prompt = self._build_prompt(task)

        try:
            response = self._client.chat(
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                    "model": self.model,
                    "temperature": 0.2,
                }
            )

        except GigaChatException as exc:
            raise LLMClientError(f"GigaChat API request failed: {exc}") from exc
        except Exception as exc:
            raise LLMClientError(f"GigaChat API request failed: {exc}") from exc

        content = response.choices[0].message.content

        if content is None:
            raise LLMResponseError("GigaChat returned an empty response.")

        payload = self._load_json_payload(content)

        return AgentResult.from_llm_payload(
            task=task,
            payload=payload,
            provider="gigachat",
            model=self.model,
        )

    def _build_prompt(self, task: str) -> str:
        return (
            f"Task: {task}\n\n"
            "Analyze the task for a Python developer project. "
            "Return JSON with these keys: analysis, complexity, steps, project_files, directory_structure, tools, technologies. "
            "For a Telegram bot task, include the core application files and a practical folder structure. "
            "Keep the output concise, structured, and ready to save to a JSON file."
        )

    def _load_json_payload(self, content: str) -> dict[str, Any]:
        cleaned = content.strip()

        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMResponseError("GigaChat returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise LLMResponseError("GigaChat response must be a JSON object.")

        return data