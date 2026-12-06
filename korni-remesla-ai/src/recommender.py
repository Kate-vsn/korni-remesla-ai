"""Модуль рекомендации и ранжирования ремесленных программ"""

from __future__ import annotations

from typing import Any

from src.text_utils import load_config, normalize_text, parse_age_range


def _calculate_age_score(
    req_range: tuple[int, int],
    prog_min: int,
    prog_max: int,
) -> float:
    """Вычисляет степень соответствия возрастного диапазона (от 0.0 до 1.0)."""
    req_min, req_max = req_range
    overlap_min = max(req_min, prog_min)
    overlap_max = min(req_max, prog_max)

    if overlap_min > overlap_max:
        return 0.0

    req_span = req_max - req_min + 1
    overlap_span = overlap_max - overlap_min + 1
    return round(overlap_span / req_span, 4)


def _calculate_duration_score(
    req_duration: int | float | None,
    prog_duration: int | float,
    max_diff: float,
) -> float:
    """Вычисляет близость продолжительности занятия (от 0.0 до 1.0)."""
    if req_duration is None or req_duration <= 0:
        return 1.0
    diff = abs(float(req_duration) - float(prog_duration))
    return max(0.0, 1.0 - diff / max_diff)


def recommend_program(
    params: dict[str, Any],
    programs: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Подбирает и ранжирует программы мастер-классов по параметрам запроса.

    Сложность: O(P * T + P log P), где P — число программ, T — число инструментов.
    """
    age_range = parse_age_range(params.get("age"))
    if age_range is None:
        return []

    cfg = (config or load_config())["recommender"]
    weights: dict[str, float] = cfg["weights"]
    max_duration_diff: float = float(cfg["max_duration_diff_minutes"])
    large_group_threshold: int = cfg["large_group_threshold"]
    subgroup_threshold: int = cfg["subgroup_recommendation_threshold"]

    raw_tools: list[str] | None = params.get("available_tools")
    available_tools_norm: set[str] = {
        normalize_text(tool) for tool in (raw_tools or []) if tool and str(tool).strip()
    }

    req_duration = params.get("duration_minutes")
    participants_count = params.get("participants_count")

    recommendations: list[dict[str, Any]] = []

    for program in programs:
        prog_min = int(program["age_min"])
        prog_max = int(program["age_max"])

        age_score = _calculate_age_score(age_range, prog_min, prog_max)
        if age_score == 0.0:
            continue

        prog_duration = int(program["duration_minutes"])
        duration_score = _calculate_duration_score(
            req_duration, prog_duration, max_duration_diff
        )

        req_tools_raw: list[str] = program.get("required_tools") or []
        missing_tools: list[str] = [
            tool
            for tool in req_tools_raw
            if normalize_text(tool) not in available_tools_norm
        ]

        if not req_tools_raw:
            tools_score = 1.0
        else:
            matched_count = len(req_tools_raw) - len(missing_tools)
            tools_score = matched_count / len(req_tools_raw)

        total_score = (
            weights["age"] * age_score
            + weights["duration"] * duration_score
            + weights["tools"] * tools_score
        )
        rounded_score = round(min(max(total_score, 0.0), 1.0), 4)

        reasons: list[str] = [
            f"Возраст подходит ({prog_min}–{prog_max} лет, совпадение {int(age_score * 100)}%).",
            f"Длительность программы: {prog_duration} мин (близость {int(duration_score * 100)}%).",
        ]

        if not req_tools_raw:
            reasons.append("Специальные инструменты не требуются.")
        elif not missing_tools:
            reasons.append("Все необходимые инструменты в наличии.")
        else:
            reasons.append(
                f"В наличии {len(req_tools_raw) - len(missing_tools)} из {len(req_tools_raw)} инструментов."
            )

        if isinstance(participants_count, int):
            if participants_count > large_group_threshold:
                reasons.append(
                    f"Большая группа ({participants_count} чел. > {large_group_threshold}): "
                    "требуется деление на подгруппы."
                )
            elif participants_count > subgroup_threshold:
                reasons.append(
                    f"Группа > {subgroup_threshold} чел.: рекомендуется разделить на подгруппы для индивидуального контроля."
                )

        recommendations.append(
            {
                "program_id": program["id"],
                "score": rounded_score,
                "reasons": reasons,
                "missing_tools": missing_tools,
            }
        )

    recommendations.sort(key=lambda item: (-item["score"], item["program_id"]))
    return recommendations
