"""Faults a rank reports that the backend tells apart; every other fault is
the group's. Kept out of worker.py so the backend can import them without
the training env (Automodel)."""
from ..common.errors import NonFiniteGradNorm

__all__ = ["NonFiniteGradNorm", "StateMismatch"]


class StateMismatch(ValueError):
    """load_state refused before copying: the parsed adapter or optimizer
    state does not fit this tenant. File read and parse errors are group
    faults, not mismatches."""
