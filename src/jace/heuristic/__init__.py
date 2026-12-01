"""Standalone ``managym``-only Magic heuristic package (``jace.heuristic``).

Combines compiled card knowledge, color-aware mana planning, multi-blocker
combat simulation, a shared board evaluator, and selective 1-ply
``env.clone_env()`` lookahead for unfamiliar or modal interactions.
"""

from __future__ import annotations

from jace.heuristic.agent import JaceHeuristic
from jace.heuristic.board_eval import evaluate_board, score_creature, score_permanent
from jace.heuristic.knowledge import CardProfile, ManaCostSpec, load_card_knowledge

__all__ = [
    "CardProfile",
    "JaceHeuristic",
    "ManaCostSpec",
    "evaluate_board",
    "load_card_knowledge",
    "score_creature",
    "score_permanent",
]
