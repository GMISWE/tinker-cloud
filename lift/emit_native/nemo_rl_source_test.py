"""The training dataset on its way back to a NeMo RL config."""

from dataclasses import replace

import pytest
import yaml

from lift import ir
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass
from lift.frontends.nemo_rl import elaborate_sft
from lift.frontends.nemo_rl_dataset_test import _lift
from lift.pass_manager import PassManager
from lift.passes import default_registry
from lift.stream import stream_layers

SQUAD = ir.Conversations(ir.NamedMapping("nemo_rl.squad"), ir.HubSource("rajpurkar/squad"))
TWO_FIELDS = ir.PromptResponse("input", "output", messages_column_wins=True)

ROUND_TRIPS = [
    {"dataset_name": "squad", "split": "validation"},
    {
        "dataset_name": "ResponseDataset",
        "data_path": "/a.jsonl",
        "input_key": "q",
        "output_key": "a",
        "split_validation_size": 64,
        "seed": 7,
    },
    {"dataset_name": "ResponseDataset", "data_path": "org/set", "subset": "cfg", "split": "dev"},
    {"dataset_name": "OpenMathInstruct-2", "output_key": "generated_solution", "split_validation_size": 0},
    {"dataset_name": "OpenMathInstruct-2"},
]


def _emit(program: ir.Program, profile=None, assets=None):
    native_pass = EmitNativeNemoRLPass(profile=profile, assets=assets)
    return PassManager(native_pass.name, default_registry() | {native_pass.name: native_pass}).run(program)


def _emitted_train(lifted, program=None) -> dict:
    emitted, report = _emit(program or lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    return yaml.safe_load(emitted.yaml_text)["data"]["train"]


def _with_conversations(program: ir.Program, conversations: ir.Conversations) -> ir.Program:
    layers = stream_layers(program.stream)
    render = replace(layers.render, inner=conversations)
    tokenize = replace(layers.tokenize, inner=render)
    return replace(program, stream=replace(layers.batches, inner=replace(layers.truncate, inner=tokenize)))


@pytest.mark.parametrize("train", ROUND_TRIPS, ids=lambda train: train["dataset_name"])
def test_round_trip_keeps_the_program(tmp_path, train):
    """Catches a dataset knob the emitter does not write back (the field
    names, the subset, the split size, a class default): the emitted config
    lifts to another program."""
    lifted = _lift(tmp_path, train, {})
    assert lifted.unmapped == []
    emitted, report = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    again = tmp_path / "again.yaml"
    again.write_text(emitted.yaml_text)
    relifted = elaborate_sft(str(again))
    assert relifted.program.hash == lifted.program.hash
    assert relifted.unmapped == []


def test_round_trip_writes_the_values_of_the_term(tmp_path):
    """Catches the emitter writing dataset_name and split only."""
    file_train = _emitted_train(_lift(tmp_path, ROUND_TRIPS[1], {}))
    assert {key: file_train[key] for key in ("input_key", "output_key", "split_validation_size", "seed")} == {
        "input_key": "q",
        "output_key": "a",
        "split_validation_size": 64,
        "seed": 7,
    }
    assert _emitted_train(_lift(tmp_path, ROUND_TRIPS[2], {}))["subset"] == "cfg"


def test_round_trip_profile_never_overrides_the_term(tmp_path):
    """Catches a dataset key the profile kept as inert for one class written
    into the config of another: the squad config's subset became the config
    name of a Hugging Face dataset, or made a data file unloadable."""
    squad = _lift(tmp_path, {"dataset_name": "squad", "subset": "zz"}, {})
    assert squad.profile["data.train.subset"] == "zz"
    hub = _lift(tmp_path, ROUND_TRIPS[2], {}).program
    assert _emitted_train(squad, hub)["subset"] == "cfg"
    file = _lift(tmp_path, {"dataset_name": "ResponseDataset", "data_path": "/a.jsonl"}, {}).program
    assert "subset" not in _emitted_train(squad, file)


def test_round_trip_a_default_subset_does_not_reach_a_source_without_one(tmp_path):
    """Catches a data.default.subset of the profile, which NeMo RL would give
    data.train, deciding the config name of a program that has none."""
    with_default = _lift(tmp_path, {"dataset_name": "squad"}, {"subset": "zz"})
    hub = _lift(tmp_path, {"dataset_name": "ResponseDataset", "data_path": "org/set"}, {}).program
    emitted, _ = _emit(hub, with_default.profile, with_default.assets)
    again = tmp_path / "again.yaml"
    again.write_text(emitted.yaml_text)
    assert elaborate_sft(str(again)).program.hash == hub.hash


@pytest.mark.parametrize(
    "conversations",
    [
        ir.Conversations(ir.MessagesColumn("chat"), ir.FileSource("/a.jsonl")),
        ir.Conversations(ir.MessagesColumn("messages"), ir.FileSource("/a.jsonl")),
        ir.Conversations(ir.NamedMapping("other.mapping"), ir.HubSource("rajpurkar/squad")),
        ir.Conversations(ir.NamedMapping("nemo_rl.squad"), ir.HubSource("org/other")),
        replace(SQUAD, inner=ir.Holdout(0.1, 42, ir.HoldoutPart.TRAIN, SQUAD.inner)),
        ir.Conversations(TWO_FIELDS, ir.Holdout(0.1, 42, ir.HoldoutPart.HELD_OUT, ir.FileSource("/a.jsonl"))),
        ir.Conversations(TWO_FIELDS, ir.FileSource("/data/saved_dir")),
        ir.Conversations(TWO_FIELDS, ir.HubSource("org/rows.json")),
        ir.Conversations(replace(TWO_FIELDS, messages_column_wins=False), ir.FileSource("/a.jsonl")),
    ],
    ids=[
        "messages-column-other",
        "messages-column",
        "unknown-named-mapping",
        "squad-mapping-other-source",
        "squad-holdout",
        "held-out-part",
        "file-without-suffix",
        "hub-with-file-suffix",
        "two-fields-always-on-a-file",
    ],
)
def test_refused_term_no_dataset_class_yields(tmp_path, conversations):
    """Catches a term emitted as the nearest dataset class: the config then
    trains on other rows or other text than the program says, at a claimed E0."""
    program = _with_conversations(_lift(tmp_path, {"dataset_name": "squad"}, {}).program, conversations)
    _, report = _emit(program)
    assert report.stopped
    assert report.records[-1].refusal.witness == conversations.canon()
