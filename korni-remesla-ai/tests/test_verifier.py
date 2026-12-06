"""Тесты для модуля проверки ответов AI-методиста"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.verifier import verify_answer

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def dataset() -> dict:
    with (ROOT_DIR / "dataset.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def test_verify_answer_all_qa_pairs(dataset: dict) -> None:
    """Прогон всех 12 пар Q1–Q12 из Приложения 1."""
    kb = dataset["knowledge_base"]
    for item in dataset["qa_pairs"]:
        res = verify_answer(item["question"], item["answer"], kb)
        assert res["verdict"] == item["expected"], (
            f"Неверный вердикт для {item['id']}: получено {res['verdict']}, "
            f"ожидалось {item['expected']}. Нарушения: {res['violations']}"
        )
        assert 0.0 <= res["confidence"] <= 1.0


def test_verify_answer_safety_violation_q4(dataset: dict) -> None:
    """EDGE-кейс Q4: нарушение техники безопасности (клеевой пистолет для детей)."""
    kb = dataset["knowledge_base"]
    q4 = next(q for q in dataset["qa_pairs"] if q["id"] == "Q4")

    res = verify_answer(q4["question"], q4["answer"], kb)
    assert res["verdict"] == "inconsistent"
    assert res["violations"][0]["type"] == "safety_violation"


def test_verify_answer_fact_errors_q2_q7(dataset: dict) -> None:
    """Проверка фактологических ошибок в возрасте (Q2) и инструментах (Q7)."""
    kb = dataset["knowledge_base"]
    for q_id in ("Q2", "Q7"):
        item = next(q for q in dataset["qa_pairs"] if q["id"] == q_id)
        res = verify_answer(item["question"], item["answer"], kb)
        assert res["verdict"] == "inconsistent"
        assert any(v["type"] == "fact_error" for v in res["violations"])


def test_verify_answer_unsupported_claims_q10_q11(dataset: dict) -> None:
    """EDGE-кейсы Q10 и Q11: утверждения, отсутствующие в базе знаний."""
    kb = dataset["knowledge_base"]
    for q_id in ("Q10", "Q11"):
        item = next(q for q in dataset["qa_pairs"] if q["id"] == q_id)
        res = verify_answer(item["question"], item["answer"], kb)
        assert res["verdict"] == "inconsistent"
        assert any(v["type"] == "unsupported_claim" for v in res["violations"])


def test_verify_answer_out_of_scope_q6_q12(dataset: dict) -> None:
    """EDGE-кейсы Q6 и Q12: вопросы вне предметной области базы знаний."""
    kb = dataset["knowledge_base"]
    for q_id in ("Q6", "Q12"):
        item = next(q for q in dataset["qa_pairs"] if q["id"] == q_id)
        res = verify_answer(item["question"], item["answer"], kb)
        assert res["verdict"] == "out_of_scope"
        assert res["violations"] == []
