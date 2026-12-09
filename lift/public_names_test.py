"""The names lift offers: the optimizer and adapter fields, and the pass names."""

from dataclasses import fields

import pytest

from lift import ir
from lift.emit import EMIT_PIPELINE, emit_registry
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass
from lift.pass_manager import PassManager
from lift.passes import COLLAPSE_PIPELINE, DEFAULT_PIPELINE, LEDGER_PIPELINE, PERMISSIVE_PIPELINE, default_registry


def test_optimizer_and_adapter_fields_carry_the_sdk_names():
    """Catches a field that kept or regained an abbreviation (b1, wd, clip, r):
    the emitter copies these fields to AdamParams keys of the same names."""
    assert [field.name for field in fields(ir.AdamW)] == [
        "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm", "loc",
    ]
    assert [field.name for field in fields(ir.Lora)] == ["rank", "alpha", "targets", "loc"]


def test_the_registries_hold_the_pass_names():
    """Catches a pass registered under another name than the one pipelines are
    written with, and a pass added or dropped without its name being decided."""
    assert sorted(default_registry()) == [
        "loss-canonicalize",
        "loss-globalize-mean",
        "require<hash>",
        "require<holes>",
        "require<leaks>",
        "schedule-canonicalize",
        "schedule-fold-warmup",
        "verify",
    ]
    assert sorted(set(emit_registry()) - set(default_registry())) == [
        "convert-op-stream-to-recipe",
        "convert-trainir-to-op-stream",
    ]
    assert EmitNativeNemoRLPass.name == "convert-trainir-to-nemo-rl"


@pytest.mark.parametrize("pipeline", [DEFAULT_PIPELINE, PERMISSIVE_PIPELINE, LEDGER_PIPELINE, COLLAPSE_PIPELINE])
def test_every_shipped_pipeline_names_registered_passes(pipeline):
    """Catches a pipeline constant left behind by a pass rename: the manager
    refuses an unknown name only when the pipeline is built."""
    PassManager(pipeline, default_registry())
    PassManager(EMIT_PIPELINE, emit_registry())


@pytest.mark.parametrize("old_name", ["wf", "norm-canon", "hash", "select", "emit"])
def test_an_old_pass_name_is_an_unknown_pass(old_name):
    """Catches an alias that keeps an old pass name working beside the new one."""
    with pytest.raises(KeyError, match="unknown pass"):
        PassManager(old_name, emit_registry())
