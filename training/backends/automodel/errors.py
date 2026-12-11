"""Faults a rank reports that the backend tells apart; every other fault is
the group's. Kept out of worker.py so the backend can import them without
the training env (Automodel)."""
from ..common.errors import NonFiniteGradNorm

__all__ = ["NonFiniteGradNorm", "StateMismatch"]


class StateMismatch(ValueError):
    """load_state refused: the checkpoint's files do not parse, its keys or
    tensor shapes are not this model's LoRA parameters', or its optimizer state
    is another family's; nothing was copied, the group is intact."""
