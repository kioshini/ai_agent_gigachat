from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from agent import TaskAgent
from llm_client import GigaChatClient, LLMClientError, LLMResponseError
from logger import setup_logger
from models import AgentResult, PlanStep
from storage import JsonStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GigaChat AI agent for task analysis")
    parser.add_argument(
        "task",
        nargs="*",
        help="Task description. If omitted, the program asks interactively.",
    )
    return parser.parse_args()


def resolve_task(args: argparse.Namespace) -> str:
    if args.task:
        return " ".join(args.task).strip()
    return input("Введите задачу для агента: ").strip()


def format_steps(steps: list[PlanStep]) -> str:
    lines = []
    for step in steps:
        lines.append(f"{step.order}. {step.title} — {step.description}")
    return "\n".join(lines)


def format_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def print_result(result: AgentResult, output_path: Path) -> None:
    print("\n=== Анализ задачи ===")
    print(result.analysis)
    print(f"\nСложность: {result.complexity}/10")
    print("\nПошаговый план:")
    print(format_steps(result.steps))
    print("\nФайлы проекта:")
    print(format_list(result.project_files))
    print("\nСтруктура каталогов:")
    print("\n".join(result.directory_structure))
    print("\nИнструменты:")
    print(format_list(result.tools))
    print("\nТехнологии:")
    print(format_list(result.technologies))
    print(f"\nJSON сохранён в: {output_path}")


def main() -> int:
    load_dotenv()
    args = parse_args()
    task = resolve_task(args)

    logger = setup_logger()

    if not task:
        print("Задача не может быть пустой.")
        return 1

    try:
        llm_client = GigaChatClient.from_env()
        storage = JsonStorage.from_env()
        agent = TaskAgent(llm_client=llm_client, storage=storage, logger=logger)
        result = agent.run(task)
    except ValueError as exc:
        logger.error("%s", exc)
        print(f"Ошибка: {exc}")
        return 1
    except (LLMClientError, LLMResponseError) as exc:
        logger.error("AI request failed: %s", exc)
        print(f"Ошибка API: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nРабота прервана пользователем.")
        return 130
    except Exception as exc:
        logger.exception("Unexpected error")
        print(f"Непредвиденная ошибка: {exc}")
        return 1

    print_result(result, storage.file_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())