"""Тесты для модуля расчёта расходных материалов"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.materials import calculate_materials

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def catalog() -> list[dict]:
    with (ROOT_DIR / "catalog.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def programs_by_id(catalog: list[dict]) -> dict[str, dict]:
    return {item["id"]: item for item in catalog}


@pytest.mark.parametrize("invalid_count", [0, -1, -15])
def test_calculate_materials_invalid_participants_raises(
    programs_by_id: dict[str, dict],
    invalid_count: int,
) -> None:
    """Количество участников <= 0 должно вызывать ValueError."""
    with pytest.raises(ValueError):
        calculate_materials(programs_by_id["sosna_rezb"], invalid_count)


def test_calculate_materials_rounding_and_standard_group(
    programs_by_id: dict[str, dict],
) -> None:
    """Проверка умножения и округления total_quantity до 1 знака"""
    result = calculate_materials(programs_by_id["dub_pletenie"], participants_count=5)

    assert len(result["items"]) == 2
    assert result["items"][0] == {
        "name": "Дубовые прутья",
        "quantity_per_person": 6,
        "total_quantity": 30.0,
        "unit": "шт",
    }
    assert result["items"][1] == {
        "name": "Клей ПВА",
        "quantity_per_person": 0.5,
        "total_quantity": 2.5,
        "unit": "мл",
    }
    assert result["notes"] == []


def test_calculate_materials_fractional_rounding() -> None:
    """Проверка округления дробных значений до 1 знака после запятой."""
    mock_program = {
        "id": "test_prog",
        "title": "Тест",
        "materials_calc": [{"name": "Лак", "per_person": 0.333, "unit": "мл"}],
    }
    result = calculate_materials(mock_program, participants_count=7)
    assert result["items"][0]["total_quantity"] == 2.3


def test_calculate_materials_null_materials_calc(
    programs_by_id: dict[str, dict],
) -> None:
    """EDGE-кейс: программа без materials_calc (lipa_vypilovka)."""
    result = calculate_materials(
        programs_by_id["lipa_vypilovka"], participants_count=10
    )

    assert result["items"] == []
    assert any("отсутствуют нормы расхода" in note for note in result["notes"])


def test_calculate_materials_typo_correction(
    programs_by_id: dict[str, dict],
) -> None:
    """EDGE-кейс: исправление опечатки «Кора елы» в el_mozaika."""
    result = calculate_materials(programs_by_id["el_mozaika"], participants_count=10)

    assert result["items"][0]["name"] == "Кора ели"
    assert result["items"][0]["total_quantity"] == 40.0
    assert any("скорректировано" in note for note in result["notes"])


def test_calculate_materials_large_group_note(
    programs_by_id: dict[str, dict],
) -> None:
    """EDGE-кейс: группа > 20 человек добавляет предупреждение о подгруппах."""
    result = calculate_materials(programs_by_id["bereza_rospis"], participants_count=25)

    assert result["items"][0]["total_quantity"] == 75.0
    assert any("подгруппы" in note for note in result["notes"])
