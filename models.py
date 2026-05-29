from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field '{field_name}' must be a non-empty string.")
    return value.strip()


def _ensure_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' must be an integer.")

    if isinstance(value, int):
        return value

    if isinstance(value, float) and value.is_integer():
        return int(value)

    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return int(text)

        match = re.search(r"-?\d+", text)
        if match:
            return int(match.group(0))

    raise ValueError(f"Field '{field_name}' must be an integer.")


def _normalize_complexity(value: Any) -> int:
    if isinstance(value, dict):
        for key in ("complexity", "value", "level", "score"):
            if key in value:
                try:
                    return _normalize_complexity(value[key])
                except ValueError:
                    continue

    if isinstance(value, str):
        lower_value = value.strip().lower()
        descriptor_map = {
            "beginner": 2,
            "easy": 3,
            "low": 3,
            "simple": 3,
            "intermediate": 6,
            "medium": 5,
            "moderate": 5,
            "hard": 8,
            "advanced": 8,
            "high": 8,
            "complex": 9,
            "expert": 10,
        }

        for keyword, score in descriptor_map.items():
            if re.search(rf"\b{re.escape(keyword)}\b", lower_value):
                return score

    try:
        return max(1, min(10, _ensure_int(value, "complexity")))
    except ValueError as exc:
        raise ValueError("Field 'complexity' must be an integer.") from exc


def _ensure_list_of_text(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"Field '{field_name}' must be a list.")

    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"Every item in '{field_name}' must be a string.")

        text = item.strip()
        if text:
            items.append(text)

    return items


def _normalize_steps(value: Any) -> list[PlanStep]:
    if not isinstance(value, list) or not value:
        raise ValueError("Field 'steps' must be a non-empty list.")

    steps: list[PlanStep] = []
    for index, item in enumerate(value, start=1):
        if isinstance(item, dict):
            step = PlanStep.from_dict(item)
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            step = PlanStep(
                order=index,
                title=_derive_step_title(text),
                description=text,
            )
        else:
            raise ValueError("Every item in 'steps' must be a string or an object.")

        steps.append(step)

    if not steps:
        raise ValueError("Field 'steps' must be a non-empty list.")

    steps.sort(key=lambda step: step.order)
    return steps


def _derive_step_title(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip(" -–—:;.")
    if not normalized:
        return "Step"

    words = normalized.split()
    if len(words) <= 8:
        return normalized

    return " ".join(words[:8]) + "..."


def _normalize_project_files(value: Any) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError("Field 'project_files' must be a non-empty list.")

    files: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("Every item in 'project_files' must be a string.")

        text = item.strip()
        if not text:
            continue

        label = re.split(r"\s[-—:]\s", text, maxsplit=1)[0].strip().rstrip(".")
        files.append(label or text)

    if not files:
        raise ValueError("Field 'project_files' must be a non-empty list.")

    return files


def _flatten_directory_structure(value: Any, indent: int = 0) -> list[str]:
    prefix = "  " * indent

    if value is None:
        return []

    if isinstance(value, str):
        text = value.strip()
        return [f"{prefix}{text}"] if text else []

    if isinstance(value, dict):
        lines: list[str] = []
        for key, child in value.items():
            key_text = str(key).strip()
            if not key_text:
                continue

            folder_name = key_text.rstrip("/") + "/"
            lines.append(f"{prefix}{folder_name}")
            lines.extend(_flatten_directory_structure(child, indent + 1))

        return lines

    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            lines.extend(_flatten_directory_structure(item, indent))
        return lines

    raise ValueError("Field 'directory_structure' must be a list, object, or string.")


@dataclass(slots=True)
class PlanStep:
    order: int
    title: str
    description: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanStep:
        return cls(
            order=_ensure_int(data.get("order"), "order"),
            title=_ensure_text(data.get("title"), "title"),
            description=_ensure_text(data.get("description"), "description"),
        )


@dataclass(slots=True)
class AgentResult:
    task: str
    analysis: str
    complexity: int
    steps: list[PlanStep]
    project_files: list[str]
    directory_structure: list[str]
    tools: list[str]
    technologies: list[str]
    created_at: str = field(default_factory=_utc_now_iso)
    provider: str = "gigachat"
    model: str = "GigaChat-2-Max"

    @classmethod
    def from_llm_payload(
        cls,
        task: str,
        payload: dict[str, Any],
        provider: str,
        model: str,
    ) -> AgentResult:
        analysis = _ensure_text(payload.get("analysis"), "analysis")
        complexity = _normalize_complexity(payload.get("complexity"))

        steps = _normalize_steps(payload.get("steps"))
        project_files = _normalize_project_files(payload.get("project_files"))
        directory_structure = _flatten_directory_structure(payload.get("directory_structure"))
        tools = _ensure_list_of_text(payload.get("tools"), "tools")
        technologies = _ensure_list_of_text(payload.get("technologies"), "technologies")

        return cls(
            task=_ensure_text(task, "task"),
            analysis=analysis,
            complexity=complexity,
            steps=steps,
            project_files=project_files,
            directory_structure=directory_structure,
            tools=tools,
            technologies=technologies,
            provider=provider,
            model=model,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)