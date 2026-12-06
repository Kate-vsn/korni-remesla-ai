"""Утилиты нормализации текста, парсинга параметров и загрузки конфигурации"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

# Предкомпилированные регулярные выражения для O(L) обработки строк
_NON_WORD_RE = re.compile(r"[^a-zа-я0-9\s-]+")
_WHITESPACE_RE = re.compile(r"\s+")
_AGE_RANGE_RE = re.compile(r"(\d+)\s*[-–—]\s*(\d+)")
_AGE_SINGLE_RE = re.compile(r"(\d+)")
_PAREN_COMMENT_RE = re.compile(r"\s*\([^)]*\)")
_STEM_SUFFIX_RE = re.compile(
    r"(?:ами|ями|ого|ему|ыми|ими|ая|яя|ое|ее|ые|ие|ый|ий|ой|ом|ем|ах|ях|ов|ев|ей|ия|ие|ию|ам|ям|у|ю|а|я|о|е|ы|и|ь)$"
)

STOP_WORDS: frozenset[str] = frozenset(
    {
        "для",
        "при",
        "или",
        "что",
        "как",
        "это",
        "если",
        "надо",
        "нужно",
        "нужны",
        "можно",
        "ли",
        "из",
        "на",
        "по",
        "от",
        "до",
        "за",
        "со",
        "об",
        "не",
        "но",
        "да",
        "же",
        "бы",
        "их",
        "его",
        "ее",
        "они",
        "мы",
        "вы",
        "он",
        "она",
        "оно",
        "к",
        "в",
        "с",
        "у",
        "о",
        "и",
        "а",
    }
)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


@lru_cache(maxsize=4)
def load_config(config_path: str | Path = _DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Загружает конфигурацию из JSON-файла с кешированием."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_text(text: str) -> str:
    """Приводит строку к нижнему регистру, заменяет 'ё' на 'е' и убирает лишнюю пунктуацию"""
    cleaned = text.lower().replace("ё", "е")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


@lru_cache(maxsize=2048)
def stem_word(word: str) -> str:
    """Выполняет легкий детерминированный стемминг русского слова за O(1)"""
    if len(word) <= 3 or word.isdigit():
        return word
    stemmed = _STEM_SUFFIX_RE.sub("", word)
    return stemmed if len(stemmed) >= 3 else word


def tokenize(
    text: str,
    min_length: int = 3,
    synonyms: dict[str, str] | None = None,
) -> list[str]:
    """Разбивает текст на нормализованные основы слов без стоп-слов"""
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens: list[str] = []
    for raw_token in normalized.split():
        if raw_token in STOP_WORDS:
            continue
        stem = stem_word(raw_token)
        if synonyms and stem in synonyms:
            stem = synonyms[stem]
        if len(stem) >= min_length or stem.isdigit():
            tokens.append(stem)
    return tokens


def parse_age_range(age_value: int | str | None) -> tuple[int, int] | None:
    """Извлекает диапазон возраста (min_age, max_age) из числа или грязной строки"""
    if age_value is None or isinstance(age_value, bool):
        return None

    if isinstance(age_value, int):
        return (age_value, age_value) if age_value >= 0 else None

    if isinstance(age_value, str):
        range_match = _AGE_RANGE_RE.search(age_value)
        if range_match:
            low, high = int(range_match.group(1)), int(range_match.group(2))
            return (min(low, high), max(low, high))

        single_match = _AGE_SINGLE_RE.search(age_value)
        if single_match:
            val = int(single_match.group(1))
            return (val, val)

    return None


def clean_material_name(
    raw_name: str,
    corrections: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """Очищает название материала от технических комментариев и исправляет известные опечатки"""
    without_comments = _PAREN_COMMENT_RE.sub("", raw_name).strip()
    was_modified = without_comments != raw_name.strip()

    lookup_key = normalize_text(without_comments)
    if corrections and lookup_key in corrections:
        return corrections[lookup_key], True

    return without_comments, was_modified
