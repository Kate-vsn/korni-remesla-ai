"""Точка входа для прогона полного пайплайна и генерации таблиц результатов."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.materials import calculate_materials
from src.recommender import recommend_program
from src.text_utils import load_config
from src.verifier import verify_answer

ROOT_DIR = Path(__file__).resolve().parent


def _load_json(filename: str) -> Any:
    """Загружает JSON-файл из корня проекта."""
    with (ROOT_DIR / filename).open("r", encoding="utf-8") as file:
        return json.load(file)


def run_part1_report(dataset: dict[str, Any], config: dict[str, Any]) -> str:
    """Запускает проверку ответов AI-методиста (Q1–Q12) и формирует Markdown-таблицу."""
    kb = dataset["knowledge_base"]
    qa_pairs = dataset["qa_pairs"]
    review_threshold: float = config["verifier"]["review_confidence_threshold"]

    lines = [
        "## Часть 1. Проверка ответов AI-методиста (`verify_answer`)",
        "",
        "| ID | Вопрос | Ожидалось | Вердикт | Нарушения | Confidence | Статус проверки |",
        "|---|---|---|---|---|---|---|",
    ]

    for item in qa_pairs:
        res = verify_answer(item["question"], item["answer"], kb, config=config)
        violations_str = (
            "; ".join(f"`{v['type']}`: {v['detail']}" for v in res["violations"])
            if res["violations"]
            else "—"
        )
        needs_review = (
            "Требует проверки" if res["confidence"] < review_threshold else "ОК"
        )
        lines.append(
            f"| {item['id']} | {item['question']} | `{item['expected']}` | "
            f"`{res['verdict']}` | {violations_str} | {res['confidence']:.2f} | {needs_review} |"
        )

    return "\n".join(lines)


def run_part2_report(
    dataset: dict[str, Any],
    catalog: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    """Запускает подбор программ (M1–M10) и формирует Markdown-таблицу top-1."""
    queries = dataset["recommendation_queries"]

    lines = [
        "## Часть 2. Рекомендация программы по параметрам (`recommend_program`)",
        "",
        "| ID | Параметры (возраст / чел. / мин) | Ожидаемый Top-1 | Полученный Top-1 | Score | Недостающие инструменты | Причины / примечания |",
        "|---|---|---|---|---|---|---|",
    ]

    for query in queries:
        params = query["params"]
        recs = recommend_program(params, catalog, config=config)

        param_summary = (
            f"age={params['age']}, n={params['participants_count']}, "
            f"t={params['duration_minutes']}"
        )
        expected = f"`{query['expected_top']}`" if query["expected_top"] else "`None`"

        if not recs:
            lines.append(
                f"| {query['id']} | {param_summary} | {expected} | `None` | 0.00 | — | Подходящих по возрасту программ нет |"
            )
            continue

        top = recs[0]
        missing_str = ", ".join(top["missing_tools"]) if top["missing_tools"] else "—"
        reasons_str = " ".join(top["reasons"])
        lines.append(
            f"| {query['id']} | {param_summary} | {expected} | `{top['program_id']}` | "
            f"{top['score']:.4f} | {missing_str} | {reasons_str} |"
        )

    return "\n".join(lines)


def run_part3_report(catalog: list[dict[str, Any]], config: dict[str, Any]) -> str:
    """Запускает расчёт материалов по всем программам на 5, 10 и 25 человек."""
    group_sizes = (5, 10, 25)

    lines = [
        "## Часть 3. Расчёт материалов (`calculate_materials`)",
        "",
        "| Программа | Участников | Материалы (итого) | Примечания (`notes`) |",
        "|---|---|---|---|",
    ]

    for program in catalog:
        for count in group_sizes:
            res = calculate_materials(program, count, config=config)
            if res["items"]:
                items_str = "; ".join(
                    f"{it['name']}: {it['total_quantity']} {it['unit']} "
                    f"({it['quantity_per_person']}/чел.)"
                    for it in res["items"]
                )
            else:
                items_str = "—"

            notes_str = "; ".join(res["notes"]) if res["notes"] else "—"
            lines.append(
                f"| `{program['id']}` ({program['title']}) | {count} | {items_str} | {notes_str} |"
            )

    return "\n".join(lines)


def main() -> None:
    """Запускает все три модуля и выводит сводный отчёт в консоль."""
    config = load_config()
    dataset = _load_json("dataset.json")
    catalog = _load_json("catalog.json")

    sections = [
        "# Результаты работы пайплайна «Корни ремесла»",
        run_part1_report(dataset, config),
        run_part2_report(dataset, catalog, config),
        run_part3_report(catalog, config),
    ]
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
