"""The training dataset in the recipe's dataset spec."""

from lift.emit import EMIT_PIPELINE, ObligationKind, emit_registry
from lift.frontends.nemo_rl_dataset_test import _lift
from lift.pass_manager import PassManager

RESPONSE_FILE = {"dataset_name": "ResponseDataset", "data_path": "/a.jsonl"}


def _emit(tmp_path, train: dict):
    emitted, report = PassManager(EMIT_PIPELINE, emit_registry()).run(_lift(tmp_path, train, {}).program)
    assert not report.stopped
    return emitted


def test_spec_holds_a_hub_source_with_its_config_and_split(tmp_path):
    """Catches a source written as one string: a recipe cannot tell the path
    from the config name or the split."""
    spec = _emit(tmp_path, {"dataset_name": "ResponseDataset", "data_path": "org/set", "subset": "cfg", "split": "dev"})
    assert spec.dataset_spec["source"] == {"_": "HubSource", "path": "org/set", "name": "cfg", "split": "dev"}


def test_spec_holds_a_file_source_and_the_mapping(tmp_path):
    """Catches the row mapping left out of the spec: the recipe's dataset
    builder would not know which fields hold the two turns."""
    spec = _emit(tmp_path, {**RESPONSE_FILE, "input_key": "q"}).dataset_spec
    assert spec["source"] == {"_": "FileSource", "path": "/a.jsonl"}
    assert spec["conversations"] == {
        "_": "PromptResponse",
        "input_field": "q",
        "output_field": "output",
        "messages_column_wins": True,
    }


def test_spec_holds_the_held_out_rows_only_when_there_are_some(tmp_path):
    """Catches a split the recipe never hears of (it would train on the
    validation rows), and an entry for a split nobody asked for."""
    spec = _emit(tmp_path, {**RESPONSE_FILE, "split_validation_size": 64, "seed": 7}).dataset_spec
    assert spec["holdout"] == {"size": 64, "seed": 7, "part": "train"}
    assert "holdout" not in _emit(tmp_path, RESPONSE_FILE).dataset_spec


def test_emissions_differ_with_the_mapping_and_the_held_out_rows(tmp_path):
    """Catches a dataset knob that reaches the term and not the emission's
    hash: two recipes for two programs compared equal."""
    base = _emit(tmp_path, RESPONSE_FILE).hash
    assert _emit(tmp_path, {**RESPONSE_FILE, "output_key": "y"}).hash != base
    assert _emit(tmp_path, {**RESPONSE_FILE, "split_validation_size": 0.1}).hash != base


def test_the_dataset_obligation_stays(tmp_path):
    """Catches the obligation dropped before a cookbook builder is emitted
    for the source: the emission would claim to be runnable."""
    kinds = {obligation.kind for obligation in _emit(tmp_path, RESPONSE_FILE).obligations}
    assert ObligationKind.DATASET in kinds
