"""Модуль расчёта заготовок и расходных материалов для мастер-классов"""

from __future__ import annotations

from typing import Any

from src.text_utils import clean_material_name, load_config


def calculate_materials(
    program: dict[str, Any],
    participants_count: int,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Рассчитывает необходимое количество материалов на группу участников.

    Сложность: O(M), где M — число позиций материалов в программе.
    ValueError: Если participants_count <= 0.
    """
    if participants_count <= 0:
        raise ValueError(
            f"Количество участников должно быть положительным числом, получено: {participants_count}"
        )

    cfg = (config or load_config())["materials"]
    large_group_threshold: int = cfg["large_group_threshold"]
    rounding_decimals: int = cfg["rounding_decimals"]
    corrections: dict[str, str] = cfg.get("material_name_corrections", {})

    notes: list[str] = []
    if participants_count > large_group_threshold:
        notes.append(
            f"Большая группа ({participants_count} чел. > {large_group_threshold}): "
            "рекомендуется разделить участников на подгруппы."
        )

    materials_calc: list[dict[str, Any]] | None = program.get("materials_calc")
    if not materials_calc:
        notes.append(
            f"Для программы «{program.get('title', program.get('id', 'без названия'))}» "
            "отсутствуют нормы расхода материалов (materials_calc не задан)."
        )
        return {"items": [], "notes": notes}

    items: list[dict[str, Any]] = []
    for entry in materials_calc:
        raw_name = str(entry["name"])
        cleaned_name, was_corrected = clean_material_name(raw_name, corrections)
        if was_corrected:
            notes.append(
                f"Название материала скорректировано: «{raw_name}» -> «{cleaned_name}»."
            )

        per_person = float(entry["per_person"])
        total_quantity = round(per_person * participants_count, rounding_decimals)

        items.append(
            {
                "name": cleaned_name,
                "quantity_per_person": entry["per_person"],
                "total_quantity": total_quantity,
                "unit": entry["unit"],
            }
        )

    return {"items": items, "notes": notes}
