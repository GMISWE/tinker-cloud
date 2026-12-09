"""The recipe's dataset builder, and what the cookbook cannot do for the
dataset and for the evaluation."""

import os
from dataclasses import replace

import pytest

from lift import ir
from lift.dataset import dataset_layers, with_conversations
from lift.emit import EMIT_PIPELINE, emit_registry
from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import elaborate_sft
from lift.frontends.nemo_rl_dataset_test import SHIPPED, _lift
from lift.pass_manager import PassManager

TESTDATA = os.path.dirname(SHIPPED)
MESSAGES = ir.MessagesColumn("messages", None)
FILE = ir.FileSource("/a.jsonl")
HUB = ir.HubSource("org/set", "cfg", "dev")
TWO_FIELDS = ir.PromptResponse("input", "output", messages_column_wins=True)


def _held_out(size, part=ir.HoldoutPart.TRAIN, source=FILE) -> ir.Holdout:
    return ir.Holdout(size, 7, part, source)


def _program(tmp_path, conversations: ir.Conversations, eval_rows=None, **checkpoints) -> ir.Program:
    """A program lifted from NeMo RL (jinja renderer, mask_out, horizon 60,
    no evaluation) that trains on `conversations`. With `eval_rows`, it scores
    the same mapping over those rows; `checkpoints` sets when."""
    program = _lift(tmp_path, {"dataset_name": "squad"}, {}).program
    rows = with_conversations(program.train_dataset, conversations)
    program = replace(program, train_dataset=replace(program.train_dataset, inner=rows))
    if eval_rows is not None:
        scored = with_conversations(rows, replace(conversations, inner=eval_rows))
        program = replace(program, eval_dataset=scored)
    return replace(program, checkpoints=replace(program.checkpoints, **checkpoints))


def _with_rendering(program: ir.Program, renderer: str, policy: ir.OverlengthPolicy) -> ir.Program:
    layers = dataset_layers(program.train_dataset)
    tokenize = replace(layers.tokenize, inner=replace(layers.render, renderer=renderer))
    truncate = replace(layers.truncate, inner=tokenize, policy=policy)
    return replace(program, train_dataset=replace(program.train_dataset, inner=truncate))


def _emit(program: ir.Program):
    emitted, report = PassManager(EMIT_PIPELINE, emit_registry()).run(program)
    assert not report.stopped
    return emitted


def _owed(program: ir.Program) -> set[str]:
    return {obligation.fieldname for obligation in _emit(program).obligations}


# --- the builder ---------------------------------------------------------------


def test_builder_for_a_messages_file(tmp_path):
    """Catches the builder obligation kept for the one file format the
    cookbook reads itself, and a seed passed for a split nobody asked for."""
    emitted = _emit(_program(tmp_path, ir.Conversations(MESSAGES, FILE)))
    assert emitted.dataset_spec["builder"] == {
        "class": "FromConversationFileBuilder",
        "file_path": "/a.jsonl",
        "test_size": 0,
    }
    assert "dataset_builder" not in {obligation.fieldname for obligation in emitted.obligations}


def test_builder_for_a_messages_file_with_held_out_rows(tmp_path):
    """Catches the split left out of the builder: the recipe would train on
    the rows the program holds out."""
    emitted = _emit(_program(tmp_path, ir.Conversations(MESSAGES, _held_out(64))))
    assert emitted.dataset_spec["builder"] == {
        "class": "FromConversationFileBuilder",
        "file_path": "/a.jsonl",
        "test_size": 64,
        "shuffle_seed": 7,
    }
    assert "dataset_builder" not in {obligation.fieldname for obligation in emitted.obligations}


def test_builder_for_a_messages_column_of_a_hub_dataset(tmp_path):
    """Catches the config name, the split or the column name dropped on the
    way to the cookbook's source."""
    emitted = _emit(_program(tmp_path, ir.Conversations(ir.MessagesColumn("chat", None), HUB)))
    assert emitted.dataset_spec["builder"] == {
        "class": "InterleavedChatDatasetBuilder",
        "sources": [{"path": "org/set", "name": "cfg", "split": "dev", "message_field": "chat"}],
    }
    assert "dataset_builder" not in {obligation.fieldname for obligation in emitted.obligations}


@pytest.mark.parametrize(
    "conversations", [ir.Conversations(MESSAGES, FILE), ir.Conversations(TWO_FIELDS, FILE)], ids=["builder", "none"]
)
def test_builder_common_config_obligations(tmp_path, conversations):
    """Catches the whole dataset obligation dropped with the builder: a
    builder serves the rows, and the cookbook still cuts an over-length sample
    the program masks out, and has no renderer for a template's digest."""
    lifted = _program(tmp_path, conversations)
    assert {"overlength_policy", "renderer"} <= _owed(lifted)
    assert "renderer" in _owed(_with_rendering(lifted, "model_default", ir.OverlengthPolicy.TRUNCATE))
    cookbook = _owed(_with_rendering(lifted, "qwen3", ir.OverlengthPolicy.TRUNCATE))
    assert not {"overlength_policy", "renderer"} & cookbook
    assert "overlength_policy" in _owed(_with_rendering(lifted, "qwen3", ir.OverlengthPolicy.MASK_OUT))


@pytest.mark.parametrize(
    "conversations",
    [
        ir.Conversations(TWO_FIELDS, FILE),
        ir.Conversations(ir.NamedMapping("nemo_rl.squad"), ir.HubSource("rajpurkar/squad")),
        ir.Conversations(ir.MessagesColumn("messages", "tools"), FILE),
        ir.Conversations(MESSAGES, _held_out(0.1)),
        ir.Conversations(MESSAGES, _held_out(64, source=HUB)),
        ir.Conversations(MESSAGES, ir.FileSource("/a.json")),
        ir.Conversations(ir.MessagesColumn("chat", None), FILE),
    ],
    ids=["two-fields", "named-mapping", "tools-column", "fraction", "hub-holdout", "other-suffix", "other-column"],
)
def test_builder_is_not_named_for_a_dataset_it_does_not_serve(tmp_path, conversations):
    """Catches a builder named for rows it would read otherwise: with tools
    dropped, by another split draw, from a file it cannot parse, or from a
    column it does not look at."""
    emitted = _emit(_program(tmp_path, conversations))
    assert "builder" not in emitted.dataset_spec
    assert "dataset_builder" in {obligation.fieldname for obligation in emitted.obligations}


# --- the evaluation ------------------------------------------------------------

COOKBOOK_TIMING = dict(eval_every=7, eval_at_start=True, eval_at_end=False)


def test_eval_dataset_is_in_the_spec_and_the_emission_hash(tmp_path):
    """Catches the evaluation dataset left out of the recipe: two programs
    that score different rows emitted one recipe."""
    held_out = ir.Conversations(MESSAGES, _held_out(64))
    none = _emit(_program(tmp_path, held_out))
    assert none.dataset_spec["eval_dataset"] is None
    scored = _program(tmp_path, held_out, eval_rows=_held_out(64, ir.HoldoutPart.HELD_OUT), **COOKBOOK_TIMING)
    emitted = _emit(scored)
    assert emitted.dataset_spec["eval_dataset"] == scored.eval_dataset.canon()
    capped = ir.Take(8, _held_out(64, ir.HoldoutPart.HELD_OUT))
    other = _program(tmp_path, held_out, eval_rows=capped, **COOKBOOK_TIMING)
    assert _emit(other).hash != emitted.hash


@pytest.mark.parametrize(
    "conversations,eval_rows,owed",
    [
        (ir.Conversations(MESSAGES, FILE), None, False),
        (ir.Conversations(TWO_FIELDS, FILE), None, False),
        (ir.Conversations(MESSAGES, _held_out(64)), None, True),
        (ir.Conversations(MESSAGES, _held_out(64)), _held_out(64, ir.HoldoutPart.HELD_OUT), False),
        (ir.Conversations(MESSAGES, _held_out(64)), ir.Take(32, _held_out(64, ir.HoldoutPart.HELD_OUT)), True),
        (ir.Conversations(MESSAGES, _held_out(64)), _held_out(32, ir.HoldoutPart.HELD_OUT), True),
        (ir.Conversations(MESSAGES, FILE), ir.FileSource("/v.jsonl"), True),
        (ir.Conversations(TWO_FIELDS, _held_out(64)), _held_out(64, ir.HoldoutPart.HELD_OUT), True),
    ],
    ids=[
        "none",
        "none-without-a-builder",
        "none-and-the-builder-holds-out",
        "the-builders-held-out-rows",
        "capped",
        "another-split",
        "own-source",
        "held-out-without-a-builder",
    ],
)
def test_eval_dataset_obligation(tmp_path, conversations, eval_rows, owed):
    """Catches a recipe that claims the cookbook scores the program's
    evaluation dataset when it scores other rows, none, or every held-out
    row where the program caps them."""
    program = _program(tmp_path, conversations, eval_rows, **(COOKBOOK_TIMING if eval_rows is not None else {}))
    assert ("eval_dataset" in _owed(program)) == owed


@pytest.mark.parametrize(
    "timing,owed",
    [
        (dict(eval_every=7, eval_at_start=True, eval_at_end=False), False),
        (dict(eval_every=7, eval_at_start=False, eval_at_end=False), True),
        (dict(eval_every=7, eval_at_start=True, eval_at_end=True), True),
        (dict(eval_every=None, eval_at_start=True, eval_at_end=False), True),
        (dict(eval_every=10, eval_at_start=True, eval_at_end=False), True),
    ],
    ids=["the-cookbooks", "not-at-start", "at-end", "no-period", "period-divides-the-horizon"],
)
def test_eval_timing_obligation(tmp_path, timing, owed):
    """Catches the timing judged by the two flags alone: with a period that
    divides the 60 steps NeMo RL scores the final weights, the cookbook never."""
    held_out = ir.Conversations(MESSAGES, _held_out(64))
    program = _program(tmp_path, held_out, eval_rows=_held_out(64, ir.HoldoutPart.HELD_OUT), **timing)
    assert program.horizon == 60
    assert ("eval_timing" in _owed(program)) == owed


def test_eval_timing_is_not_owed_without_an_evaluation_dataset(tmp_path):
    """Catches a timing obligation for a run that scores nothing."""
    assert "eval_timing" not in _owed(_program(tmp_path, ir.Conversations(MESSAGES, FILE)))


def test_eval_timing_of_the_shipped_config_is_owed():
    """Catches the shipped config (60 steps, period 10) called the cookbook's
    timing: NeMo RL scores the weights after step 60."""
    assert {"eval_timing", "eval_dataset"} <= _owed(elaborate_sft(SHIPPED).program)


@pytest.mark.parametrize(
    "config", ["nemo_rl_sft.yaml", "sft_openmathinstruct2.yaml", "sft_openmathinstruct2_megatron.yaml"]
)
def test_eval_keys_of_the_test_configs_are_program_or_execution_knobs(config):
    """Catches an evaluation key left a transform entry: the ledger then
    names a transform nothing performs."""
    lifted = elaborate_sft(os.path.join(TESTDATA, config))
    classes = {entry.klass for entry in lifted.ledger if entry.key.startswith("sft.val_")}
    assert classes and classes <= {KnobClass.PROGRAM, KnobClass.EXECUTION}
