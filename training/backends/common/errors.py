"""Faults that more than one backend reports the same way."""


class NonFiniteGradNorm(RuntimeError):
    """An optimizer step refused: its gradient norm is inf or NaN. The step was not taken and the
    gradients were zeroed, so the model trains on. Built from the norm alone, which is also what
    crosses a process boundary with it."""

    def __init__(self, norm: float) -> None:
        super().__init__(norm)

    def __str__(self) -> str:
        return f"grad norm is {self.args[0]}; the optimizer step was not taken and the grads were zeroed"
