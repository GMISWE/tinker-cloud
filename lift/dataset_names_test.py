"""The term says dataset, Tinker's word, where it said stream."""

import importlib
from dataclasses import fields

import pytest

from lift import adapter, certify, dataset, ir
from lift.emit import OpStreamTemplate, emit_registry

# the old names, spelled in two parts so this file holds none of them
OLD = "stream"
OLD_CLASS = "Stream"


def test_program_holds_a_train_dataset_and_an_eval_dataset():
    """Catches the old field kept, alone or beside the new ones: every reader
    of the term would have two names for one thing."""
    names = [field.name for field in fields(ir.Program)]
    assert "train_dataset" in names and "eval_dataset" in names
    assert OLD not in names and "eval_" + OLD not in names


def test_ir_exports_the_dataset_names():
    """Catches a node class or the expression type left under its old name, or
    exported under both."""
    assert "DatasetExpr" in ir.__all__ and "Batches" in ir.__all__
    assert isinstance(ir.Batches, type)
    for old in (OLD_CLASS + "Expr", "Batch" + OLD_CLASS):
        assert old not in ir.__all__ and not hasattr(ir, old)


def test_the_layers_module_is_named_for_the_dataset():
    """Catches the module renamed with an alias left at the old path."""
    assert isinstance(dataset.DatasetLayers, type) and callable(dataset.dataset_layers)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("lift." + OLD)
    assert not hasattr(dataset, OLD_CLASS + "Layers") and not hasattr(dataset, OLD + "_layers")


def test_the_certifier_names_follow():
    """Catches the certifier left behind: its functions and its check name
    are what the probes and the recorded certificates of a new run read."""
    assert callable(adapter.build_dataset) and callable(adapter.dataset_identity)
    assert callable(certify.dataset_fingerprint)
    assert certify.CheckName.DATASET_IDENTITY.value == "dataset-identity"
    assert [name.value for name in certify.CheckName if OLD in name.value] == []
    for module, old in ((adapter, "build_" + OLD), (adapter, OLD + "_identity"), (certify, OLD + "_fingerprint")):
        assert not hasattr(module, old)


def test_the_operation_stream_keeps_its_word():
    """Catches the rename spread to the names where the word carries its own
    meaning: the operations a training step submits in order."""
    assert isinstance(OpStreamTemplate, type)
    assert {"convert-trainir-to-op-stream", "convert-op-stream-to-recipe"} <= set(emit_registry())
