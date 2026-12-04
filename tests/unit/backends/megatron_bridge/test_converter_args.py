"""The classification converter reads what each path needs from its args and names a missing one: the training
path the class count and the sequence length, the forward path the sequence length.

The backend passes what each path reads (`backend.py` forward and forward_backward), so a missing one is a
caller's bug."""
import pytest

from tinkercloud.training.backends.megatron_bridge.converter import NeMo2ClassificationDataConverter
from tinkercloud.training.backends.objectives import CLASSIFICATION_CE
from tinkercloud.training.models.requests import Datum


def _datum(tokens):
    return Datum.model_validate({"model_input": {"tokens": tokens}, "loss_fn_inputs": {}})


def test_an_empty_training_batch_without_the_class_count_names_it():
    """Catches the class count read per datum: an empty batch never read it and was returned as a (0, 4) batch,
    with no word of the missing class count."""
    with pytest.raises(KeyError, match="num_labels"):
        NeMo2ClassificationDataConverter().forward_backward_to_backend([], CLASSIFICATION_CE, {"seq_length": 4})


@pytest.mark.parametrize("args, error, match", [
    (None, TypeError, "not subscriptable"),
    ({}, KeyError, "seq_length"),
])
def test_the_forward_path_takes_its_args_as_the_training_path_does(args, error, match):
    """Catches `(args or {})` and `or max(...)` on the forward path: None args and args without seq_length each
    built a batch padded to the longest input, where the training path refuses None. (A seq_length below 1 is
    refused where the backend's config loads.)"""
    with pytest.raises(error, match=match):
        NeMo2ClassificationDataConverter().forward_to_backend([_datum([5, 6, 7])], args)
