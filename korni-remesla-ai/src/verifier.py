"""Модуль проверки ответов AI-методиста на фактологическую согласованность"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.text_utils import load_config, normalize_text, tokenize

_AGE_EXTRACT_RE = re.compile(r"(\d+\s*[-–—]\s*\d+)\s*лет")
_DURATION_EXTRACT_RE = re.compile(r"(\d+)\s*мин(?:ут[аы]?)?")
_TOOLS_SECTION_RE = re.compile(r"инструменты:\s*([^.]+)", re.IGNORECASE)


def _compile_safety_rules(
    raw_rules: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Компилирует регулярные выражения правил техники безопасности."""
    compiled: list[dict[str, Any]] = []
    for rule in raw_rules:
        compiled.append(
            {
                "id": rule["id"],
                "kb_markers": set(rule["kb_markers"]),
                "target_tokens": set(rule["target_tokens"]),
                "patterns": [re.compile(pat) for pat in rule["forbidden_patterns"]],
                "detail": rule["detail"],
            }
        )
    return compiled


def _extract_facts(
    text: str, known_tools: set[str], synonyms: dict[str, str]
) -> dict[str, Any]:
    """Извлекает структурированные сущности (возраст, время, инструменты) из текста."""
    norm = normalize_text(text)

    ages = {re.sub(r"\s+", "", m.group(1)) for m in _AGE_EXTRACT_RE.finditer(norm)}
    durations = {int(m.group(1)) for m in _DURATION_EXTRACT_RE.finditer(norm)}

    tokens = set(tokenize(text, min_length=3, synonyms=synonyms))
    tools = tokens & known_tools

    return {
        "ages": ages,
        "durations": durations,
        "tools": tools,
        "tokens": tokens,
    }


def _collect_known_tools(
    knowledge_base: list[dict[str, Any]],
    synonyms: dict[str, str],
) -> set[str]:
    """Собирает множество нормализованных токенов всех инструментов из базы знаний."""
    tools: set[str] = set()
    for entry in knowledge_base:
        raw_text = entry.get("text", "")
        match = _TOOLS_SECTION_RE.search(raw_text)
        if match:
            tools.update(tokenize(match.group(1), min_length=3, synonyms=synonyms))
    return tools


def verify_answer(
    question: str,
    answer: str,
    knowledge_base: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Проверяет ответ AI-методиста по базе знаний без использования LLM.

    Сложность: O(K * L), где K — число записей в базе знаний, L — длина текста.

    Args:
        question: Вопрос пользователя.
        answer: Сгенерированный ответ AI-методиста.
        knowledge_base: Список записей базы знаний вида {"id", "topic", "text"}.
        config: Необязательный словарь конфигурации.

    Returns:
        Словарь вида {"verdict": str, "violations": list[dict], "confidence": float}.
    """
    cfg = (config or load_config())["verifier"]
    out_of_scope_threshold: float = cfg["out_of_scope_threshold"]
    unsupported_threshold: float = cfg["unsupported_claim_threshold"]
    ambiguity_penalty: float = cfg["ambiguity_penalty"]
    min_token_len: int = cfg["min_token_length"]
    synonyms: dict[str, str] = cfg.get("synonyms", {})

    q_tokens = set(tokenize(question, min_length=min_token_len, synonyms=synonyms))
    a_tokens = set(tokenize(answer, min_length=min_token_len, synonyms=synonyms))

    if not knowledge_base or (not q_tokens and not a_tokens):
        return {"verdict": "out_of_scope", "violations": [], "confidence": 0.0}

    kb_indexed: list[dict[str, Any]] = []
    topic_scores: dict[str, float] = defaultdict(float)

    for entry in knowledge_base:
        topic = entry.get("topic", "общее")
        entry_tokens = set(
            tokenize(
                f"{topic} {entry.get('text', '')}",
                min_length=min_token_len,
                synonyms=synonyms,
            )
        )
        q_overlap = len(q_tokens & entry_tokens) / max(len(q_tokens), 1)
        a_overlap = len(a_tokens & entry_tokens) / max(len(a_tokens), 1)

        relevance = 0.65 * q_overlap + 0.35 * a_overlap
        scope_signal = max(q_overlap, a_overlap)
        kb_indexed.append(
            {
                "entry": entry,
                "topic": topic,
                "tokens": entry_tokens,
                "relevance": relevance,
                "scope_signal": scope_signal,
            }
        )
        if relevance > topic_scores[topic]:
            topic_scores[topic] = relevance

    ranked_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
    best_topic, best_score = ranked_topics[0]
    max_scope_signal = max(item["scope_signal"] for item in kb_indexed)

    if max_scope_signal < out_of_scope_threshold:
        return {"verdict": "out_of_scope", "violations": [], "confidence": 0.0}

    relevant_items = [item for item in kb_indexed if item["topic"] == best_topic]
    relevant_kb_text = " ".join(item["entry"]["text"] for item in relevant_items)
    relevant_kb_tokens: set[str] = set().union(
        *(item["tokens"] for item in relevant_items)
    )

    violations: list[dict[str, str]] = []

    norm_answer = normalize_text(answer)
    compiled_rules = _compile_safety_rules(cfg.get("safety_rules", []))
    all_kb_tokens: set[str] = set().union(*(item["tokens"] for item in kb_indexed))

    for rule in compiled_rules:
        if not rule["kb_markers"].issubset(all_kb_tokens):
            continue
        if not (rule["target_tokens"] & a_tokens):
            continue
        if any(pattern.search(norm_answer) for pattern in rule["patterns"]):
            violations.append(
                {
                    "type": "safety_violation",
                    "detail": rule["detail"],
                }
            )

    # 2. Фактологическая проверка: возраст, длительность, инструменты (fact_error)
    known_tools = _collect_known_tools(knowledge_base, synonyms)
    kb_facts = _extract_facts(relevant_kb_text, known_tools, synonyms)
    ans_facts = _extract_facts(answer, known_tools, synonyms)

    if (
        ans_facts["ages"]
        and kb_facts["ages"]
        and not (ans_facts["ages"] & kb_facts["ages"])
    ):
        violations.append(
            {
                "type": "fact_error",
                "detail": (
                    f"Несоответствие возраста: в ответе {sorted(ans_facts['ages'])}, "
                    f"в базе знаний {sorted(kb_facts['ages'])}."
                ),
            }
        )

    if (
        ans_facts["durations"]
        and kb_facts["durations"]
        and not (ans_facts["durations"] & kb_facts["durations"])
    ):
        violations.append(
            {
                "type": "fact_error",
                "detail": (
                    f"Несоответствие длительности: в ответе {sorted(ans_facts['durations'])} мин, "
                    f"в базе знаний {sorted(kb_facts['durations'])} мин."
                ),
            }
        )

    wrong_tools = ans_facts["tools"] - kb_facts["tools"]
    if wrong_tools:
        violations.append(
            {
                "type": "fact_error",
                "detail": (
                    f"Указаны неподходящие инструменты для темы «{best_topic}»: "
                    f"{', '.join(sorted(wrong_tools))}."
                ),
            }
        )

    # 3. Проверка неподтвержденных утверждений (unsupported_claim)
    # Исключаем числа (проверены выше) и лексику, перефразирующую сам вопрос
    semantic_ans_tokens = {t for t in a_tokens if not t.isdigit()}
    unsupported_tokens = semantic_ans_tokens - relevant_kb_tokens - q_tokens

    if semantic_ans_tokens:
        unsupported_ratio = len(unsupported_tokens) / len(semantic_ans_tokens)
    else:
        unsupported_ratio = 0.0

    if unsupported_ratio > unsupported_threshold and not violations:
        violations.append(
            {
                "type": "unsupported_claim",
                "detail": (
                    f"В базе знаний по теме «{best_topic}» отсутствуют подтверждения для: "
                    f"{', '.join(sorted(unsupported_tokens))}."
                ),
            }
        )

    # Расчет confidence с учетом неоднозначности выбора темы в базе знаний
    supported_ratio = 1.0 - unsupported_ratio
    confidence = supported_ratio

    if len(ranked_topics) > 1:
        second_score = ranked_topics[1][1]
        if second_score > 0 and (second_score / best_score) > 0.7:
            confidence -= ambiguity_penalty

    if violations:
        confidence = min(confidence, 0.45)

    confidence = round(min(max(confidence, 0.0), 1.0), 4)
    verdict = "inconsistent" if violations else "consistent"

    return {
        "verdict": verdict,
        "violations": violations,
        "confidence": confidence,
    }
