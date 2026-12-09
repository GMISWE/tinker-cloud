"""A value outside a closed set is refused where it enters, not carried on."""

import pytest

from lift import ir
from lift.ir_test import NEMO, _prog
from lift.pass_manager import EquivalenceLevel, Outcome, PassManager
from lift.passes import default_registry


def test_a_pass_outcome_with_an_unknown_status_raises():
    """Catches a pass that misspells its status being recorded and treated as
    unchanged: the pipeline went on with the old term and reported no error."""

    class MisspeltStatusPass:
        name = "misspelt"
        level = EquivalenceLevel.E0

        def run(self, program, analyses, options):
            return Outcome("change", term=program)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown status: 'change'"):
        PassManager("misspelt", {"misspelt": MisspeltStatusPass()}).run(_prog(NEMO))


def test_loss_canonicalize_raises_on_a_loss_of_no_known_shape():
    """Catches a new loss node passing loss-canonicalize as if it were canonical:
    the report said unchanged and the emitters met a shape they never checked."""
    not_a_loss = ir.Count(ir.Tokens())
    with pytest.raises(TypeError, match="no Hole, Reduce or Nested: Count"):
        PassManager("loss-canonicalize", default_registry()).run(_prog(not_a_loss))


def test_an_unknown_repair_pass_is_refused_when_the_manager_is_built():
    """Catches a misspelt repair pass that shows only when a loss is refused,
    as a bare KeyError in mid-run; a program that is not refused never showed it."""
    with pytest.raises(KeyError, match="unknown pass: loss-globalise-mean"):
        PassManager("loss-canonicalize<policy=repair:loss-globalise-mean>", default_registry())


def test_an_unknown_refusal_policy_is_refused_when_the_manager_is_built():
    """Catches a misspelt policy that shows only on the first refused program."""
    with pytest.raises(ValueError, match="unknown refusal policy: skipp"):
        PassManager("loss-canonicalize<policy=skipp>", default_registry())
