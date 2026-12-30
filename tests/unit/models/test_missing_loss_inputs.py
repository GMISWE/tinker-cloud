"""A datum missing an input the named loss reads is refused by field. Before this the pass was queued:
verl and miles filled zeros, nemo_rl filled an all-ones SFT mask, and the fake backend completed 200."""
import pytest

from tinkercloud.training.core.loss_registry import LOSS_FNS
from tinkercloud.training.models.requests import (
    REQUIRED_LOSS_INPUTS, Datum, refuse_missing_loss_inputs,
)


def _datum(**inputs):
    tensors = {name: {"data": values} for name, values in inputs.items()}
    return Datum.model_validate({"model_input": {"tokens": [1, 2, 3]}, "loss_fn_inputs": tensors})


def test_every_published_loss_has_a_required_input_row():
    """A loss added to LOSS_FNS without a row would KeyError at submit, or skip the check."""
    assert set(REQUIRED_LOSS_INPUTS) == set(LOSS_FNS)


@pytest.mark.parametrize("loss_fn, present, missing", [
    ("cross_entropy", {"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]}, "weights"),
    ("cross_entropy", {"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]}, "target_tokens"),
    ("importance_sampling", {"logprobs": [-0.5, -0.5, -0.5], "advantages": [1.0, 1.0, 1.0]}, "logprobs"),
    ("ppo", {"logprobs": [-0.5, -0.5, -0.5], "advantages": [1.0, 1.0, 1.0]}, "advantages"),
    ("cispo", {"logprobs": [-0.5, -0.5, -0.5], "advantages": [1.0, 1.0, 1.0]}, "logprobs"),
    ("dro", {"logprobs": [-0.5, -0.5, -0.5], "advantages": [1.0, 1.0, 1.0]}, "logprobs"),
    ("gspo", {"logprobs": [-0.5, -0.5, -0.5], "advantages": [1.0, 1.0, 1.0]}, "advantages"),
])
def test_a_missing_required_input_is_refused_naming_the_datum_and_the_field(loss_fn, present, missing):
    """A check of cross_entropy alone queues an RL pass with no logprobs; a check of the first datum
    alone queues a later datum that dropped the field."""
    held = {k: v for k, v in present.items() if k != missing}
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['{missing}'\] of datum 1 is missing"):
        refuse_missing_loss_inputs([_datum(**present), _datum(**held)], loss_fn)


def test_a_complete_datum_and_an_rl_datum_without_targets_are_accepted():
    """RL may omit target_tokens; a refusal of every absent key would turn those datums away."""
    refuse_missing_loss_inputs(
        [_datum(target_tokens=[2, 3, 4], weights=[1.0, 0.0, 1.0])], "cross_entropy")
    refuse_missing_loss_inputs(
        [_datum(logprobs=[-0.5, -0.5, -0.5], advantages=[1.0, 0.0, 1.0])], "importance_sampling")
    refuse_missing_loss_inputs([_datum()], "classification_ce")
