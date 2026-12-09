"""The training dataset is read as NeMo RL reads it: data.train over data.default."""

import os

import pytest
import yaml

from lift.emit import EMIT_PIPELINE, emit_registry
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass
from lift.frontends.base import KnobClass, LiftResult
from lift.frontends.nemo_rl import LiftError, elaborate_sft, load_config
from lift.pass_manager import PassManager
from lift.passes import default_registry

SHIPPED = os.path.join(os.path.dirname(__file__), "..", "testdata", "nemo_rl_sft.yaml")


def _lift(tmp_path, train: dict, default: dict, validation: dict | None = None) -> LiftResult:
    """The shipped config with its data.train replaced and data.default extended."""
    config = load_config(SHIPPED)
    config["data"]["train"] = train
    if validation is not None:
        config["data"]["validation"] = validation
    config["data"]["default"].update(default)
    config["logger"] = {"log_dir": "logs"}  # the shipped logger names interpolate data.train.dataset_name
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return elaborate_sft(str(path))


def _ledger(lifted: LiftResult) -> dict:
    return {entry.key: (entry.klass, entry.value) for entry in lifted.ledger}


def test_a_key_data_train_lacks_is_read_from_data_default(tmp_path):
    """Catches a dataset key read from data.train only: a split or a field
    mapping set once in data.default was an unknown knob that blocked emission."""
    lifted = _lift(tmp_path, {"data_path": "/a.jsonl"}, {"dataset_name": "ResponseDataset", "split": "validation"})
    assert lifted.unmapped == []
    assert lifted.program.stream.inner.inner.inner.inner.ref == "ResponseDataset:validation"
    ledger = _ledger(lifted)
    assert ledger["data.default.dataset_name"] == (KnobClass.PROGRAM, "ResponseDataset")
    assert ledger["data.default.split"] == (KnobClass.PROGRAM, "validation")
    assert "data.train.dataset_name" not in ledger and "data.train.split" not in ledger


def test_a_default_key_that_data_train_sets_is_inert(tmp_path):
    """Catches a data.default key left unread when data.train sets the same
    one: it ended as an unknown knob, and a config NeMo RL runs was blocked."""
    lifted = _lift(tmp_path, {"dataset_name": "squad", "split": "train"}, {"dataset_name": "ResponseDataset"})
    assert lifted.unmapped == []
    ledger = _ledger(lifted)
    assert ledger["data.train.dataset_name"] == (KnobClass.PROGRAM, "squad")
    assert ledger["data.default.dataset_name"] == (KnobClass.EXECUTION, "ResponseDataset")


@pytest.mark.parametrize("train", [{"split": "train"}, {"dataset_name": None, "split": "train"}])
def test_a_config_without_a_dataset_name_raises(tmp_path, train):
    """Catches a missing or null name lifting to a source named `None:train`
    with a clean ledger; NeMo RL has no dataset class for such a config."""
    with pytest.raises(LiftError, match=r"data\.train\.dataset_name or data\.default\.dataset_name"):
        _lift(tmp_path, train, {})


def test_data_path_is_part_of_the_program(tmp_path):
    """Catches the path treated as the dataset's name or left out of the term:
    two configs that train on two files had one program hash."""
    train = {"dataset_name": "ResponseDataset", "split": "train"}
    first = _lift(tmp_path, {**train, "data_path": "/a.jsonl"}, {})
    second = _lift(tmp_path, {**train, "data_path": "/b.jsonl"}, {})
    assert first.unmapped == []
    assert _ledger(first)["data.train.data_path"] == (KnobClass.PROGRAM, "/a.jsonl")
    assert first.program.hash != second.program.hash


def test_data_path_comes_back_in_the_native_config(tmp_path):
    """Catches the native emitter writing the path into dataset_name, or
    dropping it: the emitted config named a dataset class that does not exist."""
    lifted = _lift(
        tmp_path,
        {"data_path": "/a.jsonl", "split": "train"},
        {"dataset_name": "ResponseDataset"},
        validation={"data_path": "/v.jsonl"},
    )
    native_pass = EmitNativeNemoRLPass(profile=lifted.profile, assets=lifted.assets)
    emitted, report = PassManager(native_pass.name, default_registry() | {native_pass.name: native_pass}).run(
        lifted.program
    )
    assert not report.stopped
    train = yaml.safe_load(emitted.yaml_text)["data"]["train"]
    assert train["dataset_name"] == "ResponseDataset" and train["data_path"] == "/a.jsonl"


def test_a_default_the_validation_dataset_reads_comes_back_in_the_native_config(tmp_path):
    """Catches a data.default key moved under data.train only: the validation
    dataset, which reads the same default, came back without its dataset name."""
    lifted = _lift(
        tmp_path,
        {"data_path": "/a.jsonl", "split": "train"},
        {"dataset_name": "ResponseDataset"},
        validation={"data_path": "/v.jsonl"},
    )
    native_pass = EmitNativeNemoRLPass(profile=lifted.profile, assets=lifted.assets)
    emitted, _ = PassManager(native_pass.name, default_registry() | {native_pass.name: native_pass}).run(
        lifted.program
    )
    data = yaml.safe_load(emitted.yaml_text)["data"]
    assert data["default"]["dataset_name"] == "ResponseDataset"
    assert data["validation"] == {"data_path": "/v.jsonl"}


def test_an_explicit_null_split_is_one_ledger_entry(tmp_path):
    """Catches a null split recorded twice, as None and as the default: the
    ledger then counted one knob as two program knobs."""
    lifted = _lift(tmp_path, {"dataset_name": "squad", "split": None}, {})
    splits = [entry.value for entry in lifted.ledger if entry.key == "data.train.split"]
    assert splits == ["train"]


def test_data_path_reaches_the_recipe_dataset_spec(tmp_path):
    """Catches the path dropped on the way to the tinker recipe: two configs
    that train on two files emitted one dataset spec. A source without a path
    emits no such key, so the specs of the shipped configs keep their hashes."""
    train = {"dataset_name": "ResponseDataset", "split": "train"}
    with_path, _ = PassManager(EMIT_PIPELINE, emit_registry()).run(
        _lift(tmp_path, {**train, "data_path": "/a.jsonl"}, {}).program
    )
    without_path, _ = PassManager(EMIT_PIPELINE, emit_registry()).run(_lift(tmp_path, train, {}).program)
    assert with_path.dataset_spec["data_path"] == "/a.jsonl"
    assert "data_path" not in without_path.dataset_spec
