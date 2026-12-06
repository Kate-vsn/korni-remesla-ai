"""Тесты для модуля рекомендации программ"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.recommender import recommend_program
from src.text_utils import parse_age_range

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def catalog() -> list[dict]:
    with (ROOT_DIR / "catalog.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def dataset() -> dict:
    with (ROOT_DIR / "dataset.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize(
    ("raw_age", "expected"),
    [
        (10, (10, 10)),
        ("9-11", (9, 11)),
        ("9-11лет", (9, 11)),
        ("7-12", (7, 12)),
        (" 8 - 10 лет ", (8, 10)),
        (None, None),
        ("", None),
        ("неизвестно", None),
    ],
)
def test_parse_age_range(
    raw_age: int | str | None, expected: tuple[int, int] | None
) -> None:
    """Проверка разбора целых чисел и «грязных» строковых возрастов."""
    assert parse_age_range(raw_age) == expected


def test_recommend_program_dataset_queries(
    catalog: list[dict],
    dataset: dict,
) -> None:
    """Прогон всех 10 контрольных запросов M1–M10 из Приложения 1."""
    for query in dataset["recommendation_queries"]:
        results = recommend_program(query["params"], catalog)
        top_id = results[0]["program_id"] if results else None
        assert top_id == query["expected_top"], f"Ошибка на запросе {query['id']}"


def test_recommend_program_out_of_age_returns_empty(catalog: list[dict]) -> None:
    """EDGE-кейсы M7 и M8: неподходящий возраст возвращает пустой список."""
    assert recommend_program({"age": 15, "participants_count": 10}, catalog) == []
    assert recommend_program({"age": 3, "participants_count": 5}, catalog) == []


def test_recommend_program_null_tools_and_empty_required(catalog: list[dict]) -> None:
    """EDGE-кейс M4: available_tools=None и программа без обязательных инструментов."""
    params = {
        "age": "9-11лет",
        "participants_count": 10,
        "duration_minutes": 90,
        "available_tools": None,
    }
    results = recommend_program(params, catalog)
    assert results[0]["program_id"] == "bereza_rospis"
    assert results[0]["score"] == 1.0
    assert results[0]["missing_tools"] == []


def test_recommend_program_large_group_reason(catalog: list[dict]) -> None:
    """EDGE-кейс M9: группа > 20 человек добавляет рекомендацию про подгруппы."""
    params = {
        "age": 10,
        "participants_count": 25,
        "duration_minutes": 60,
        "available_tools": ["нож-копировальник"],
    }
    results = recommend_program(params, catalog)
    assert results[0]["program_id"] == "sosna_rezb"
    assert results[0]["missing_tools"] == ["молоток", "стусло"]
    assert any("подгруппы" in reason for reason in results[0]["reasons"])
