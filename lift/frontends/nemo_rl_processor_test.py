"""The processor is read per dataset as NeMo RL reads it, and stays out of the term."""

import os
from dataclasses import fields, is_dataclass

import pytest

from lift import ir
from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import elaborate_sft, load_config
from lift.frontends.nemo_rl_dataset_test import _ledger, _lift

TESTDATA = os.path.join(os.path.dirname(__file__), "..", "testdata")
SQUAD = {"dataset_name": "squad"}
NO_DEFAULT = ("data.default.processor",)


@pytest.mark.parametrize(
    "train,default,drop,unknown",
    [
        ({}, {}, (), None),
        ({"processor": "sft_processor"}, {}, NO_DEFAULT, None),
        ({"processor": "sft_processor"}, {"processor": "other"}, (), None),
        ({}, {}, NO_DEFAULT, ("data.train.processor", "default")),
        ({}, {"processor": "other"}, (), ("data.default.processor", "other")),
        ({"processor": "other"}, {}, (), ("data.train.processor", "other")),
        ({"processor": None}, {}, (), ("data.train.processor", None)),
    ],
    ids=["default", "train-only", "train-over-default", "absent", "default-other", "train-other", "train-null"],
)
def test_processor_of_the_training_dataset(tmp_path, train, default, drop, unknown):
    """Catches the key read from data.default only, an absent key read as
    sft_processor (NeMo RL runs math_hf_data_processor), and another
    processor's config lifted as the program sft_processor runs."""
    lifted = _lift(tmp_path, {**SQUAD, **train}, default, drop=drop)
    if unknown is None:
        assert lifted.unmapped == []
    else:
        assert [(entry.key, entry.value) for entry in lifted.unmapped] == [unknown]


@pytest.mark.parametrize(
    "validation,drop,unknown",
    [
        ({}, (), []),
        ({"processor": "other"}, (), ["data.validation.processor"]),
        ({"processor": "sft_processor"}, NO_DEFAULT, ["data.train.processor"]),
        ({}, NO_DEFAULT, ["data.train.processor", "data.validation.processor"]),
    ],
    ids=["default", "other", "validation-only", "absent"],
)
def test_processor_of_a_validation_mapping_follows_the_same_rule(tmp_path, validation, drop, unknown):
    """Catches the validation dataset's processor taken from the training
    dataset's: NeMo RL reads the name per dataset."""
    lifted = _lift(tmp_path, SQUAD, {}, validation={**SQUAD, "split": "validation", **validation}, drop=drop)
    assert [entry.key for entry in lifted.unmapped] == unknown
    assert all(_ledger(lifted)[key][0] == KnobClass.UNKNOWN for key in unknown)


def test_processor_is_no_part_of_the_term():
    """Catches a node or a field for a notion only NeMo RL has: the term
    holds the step as Render, Tokenize and Truncate."""
    nodes = [getattr(ir, name) for name in ir.__all__ if is_dataclass(getattr(ir, name))]
    assert ir.Program in nodes
    assert not [name for name in ir.__all__ if "rocessor" in name]
    assert not [field.name for node in nodes for field in fields(node) if "rocessor" in field.name]


def test_processor_of_the_test_configs_is_set():
    """Catches a test config that lifts closed only by the front-end's old
    guess: without the key NeMo RL would run another processor on it."""
    standalone = load_config(os.path.join(TESTDATA, "sft_openmathinstruct2.yaml"))
    assert standalone["data"]["default"]["processor"] == "sft_processor"
    for config in ("nemo_rl_sft.yaml", "sft_openmathinstruct2.yaml", "sft_openmathinstruct2_megatron.yaml"):
        assert elaborate_sft(os.path.join(TESTDATA, config)).unmapped == []
