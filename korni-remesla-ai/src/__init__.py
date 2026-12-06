"""Модуль интеллектуальной обработки данных платформы «Корни ремесла»."""

from src.materials import calculate_materials
from src.recommender import recommend_program
from src.verifier import verify_answer

__all__ = [
    "calculate_materials",
    "recommend_program",
    "verify_answer",
]
