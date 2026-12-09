"""The evaluation dataset, the processor and the openai_format class on their
way back to a NeMo RL config."""

from dataclasses import replace

import pytest
import yaml

from lift import ir
from lift.dataset import dataset_layers, with_conversations
from lift.emit_native.nemo_rl_source_test import _emit, _with_conversations
from lift.frontends.nemo_rl import elaborate_sft
from lift.frontends.nemo_rl_dataset_test import _lift

RESPONSE_FILE = {"dataset_name": "ResponseDataset", "data_path": "/a.jsonl"}
OPENAI = {"dataset_name": "openai_format", "data_path": "/a.jsonl"}
SQUAD = {"dataset_name": "squad"}
HELD_OUT = dict(
    train={**RESPONSE_FILE, "split_validation_size": 64},
    sft={"val_batches": 4, "val_global_batch_size": 128, "val_period": 5},
)
# name -> the arguments of _lift after tmp_path
CONFIGS = {
    "held-out-rows": HELD_OUT,
    "validation-mapping": dict(
        train=SQUAD,
        validation={"dataset_name": "squad", "split": "validation"},
        sft={"val_period": 5, "val_at_end": True, "val_batches": 0},
    ),
    "openai-format-no-tools": dict(train={**OPENAI, "chat_key": "chat", "tool_key": None}),
    "openai-format": dict(train=OPENAI),
    "no-evaluation-set": dict(train=SQUAD),
    "held-out-rows-nothing-scores": {**HELD_OUT, "sft": {**HELD_OUT["sft"], "val_period": 0, "val_at_start": False}},
    "openai-format-null-over-a-default": dict(
        train={**OPENAI, "system_prompt": None}, default={"system_prompt": "You are X"}
    ),
}


def _lifted(tmp_path, name: str):
    arguments = {"default": {}, **CONFIGS[name]}
    lifted = _lift(tmp_path, arguments.pop("train"), arguments.pop("default"), **arguments)
    assert lifted.unmapped == []
    return lifted


def _yaml(tmp_path, name: str) -> dict:
    lifted = _lifted(tmp_path, name)
    emitted, report = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    return yaml.safe_load(emitted.yaml_text)


def _refused(lifted, program: ir.Program) -> bool:
    """Whether the emitter refuses `program`, a variant of the lifted one, which it must emit."""
    _, control = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not control.stopped
    _, report = _emit(program, lifted.profile, lifted.assets)
    return report.stopped and report.records[-1].refusal is not None


@pytest.mark.parametrize("name", CONFIGS)
def test_round_trip_keeps_the_program_and_the_processor(tmp_path, name):
    """Catches a key of the evaluation side, of the openai_format class or the
    processor that the emitter does not write from the term: the emitted
    config lifts to another program, or runs NeMo RL's default processor."""
    lifted = _lifted(tmp_path, name)
    emitted, report = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    again = tmp_path / "again.yaml"
    again.write_text(emitted.yaml_text)
    relifted = elaborate_sft(str(again))
    assert relifted.program.hash == lifted.program.hash
    assert relifted.unmapped == []
    assert yaml.safe_load(emitted.yaml_text)["data"]["train"]["processor"] == "sft_processor"


def test_round_trip_writes_the_cap_in_batches(tmp_path):
    """Catches the cap carried from the profile, or written as rows."""
    assert _yaml(tmp_path, "held-out-rows")["sft"]["val_batches"] == 4


def test_round_trip_writes_the_validation_mapping_and_the_timing(tmp_path):
    """Catches a validation dataset written without its class, split or
    processor, and a timing flag left at the framework's default."""
    config = _yaml(tmp_path, "validation-mapping")
    assert config["data"]["validation"] == {"dataset_name": "squad", "split": "validation", "processor": "sft_processor"}
    assert config["sft"]["val_at_end"] is True


def test_round_trip_writes_a_null_tool_key_and_no_loader_flag_without_tools(tmp_path):
    """Catches a null left out: the class would then read its default tools
    column, and the config would give the template tools the program has not."""
    train = _yaml(tmp_path, "openai-format-no-tools")["data"]["train"]
    assert "tool_key" in train and train["tool_key"] is None
    assert "use_preserving_dataset" not in train


def test_round_trip_writes_the_loader_flag_with_a_tools_column(tmp_path):
    """Catches the flag left out when rows carry tools: the class's standard
    loader is the one its own warning calls unsafe for them."""
    assert _yaml(tmp_path, "openai-format")["data"]["train"]["use_preserving_dataset"] is True


@pytest.mark.parametrize("name", ["no-evaluation-set", "held-out-rows-nothing-scores"])
def test_round_trip_writes_no_period_when_nothing_is_scored(tmp_path, name):
    """Catches the period left out: NeMo RL's default is 10, and it would
    score rows the program does not, or stop for want of a set."""
    assert _yaml(tmp_path, name)["sft"]["val_period"] == 0


def test_round_trip_writes_a_null_over_a_default_system_prompt(tmp_path):
    """Catches a null left out where data.default sets the key: NeMo RL fills
    it in and puts the system message before every conversation."""
    config = _yaml(tmp_path, "openai-format-null-over-a-default")
    assert config["data"]["default"]["system_prompt"] == "You are X"
    assert "system_prompt" in config["data"]["train"] and config["data"]["train"]["system_prompt"] is None


def _with_eval_layer(program: ir.Program, layer: str, **changed) -> ir.Program:
    """The program with one field of its evaluation dataset's Render, Tokenize or Truncate changed."""
    layers = dataset_layers(program.eval_dataset)
    render = replace(layers.render, **changed) if layer == "render" else layers.render
    tokenize = replace(layers.tokenize, inner=render, **(changed if layer == "tokenize" else {}))
    truncate = replace(layers.truncate, inner=tokenize, **(changed if layer == "truncate" else {}))
    return replace(program, eval_dataset=truncate)


def _with_eval_rows(program: ir.Program, rows: ir.DatasetExpr) -> ir.Program:
    """The program with the rows beneath its evaluation conversations replaced."""
    conversations = replace(dataset_layers(program.eval_dataset).conversations, inner=rows)
    return replace(program, eval_dataset=with_conversations(program.eval_dataset, conversations))


def test_refused_term_cap_that_is_no_whole_number_of_batches(tmp_path):
    """Catches a cap rounded to the nearest batch: the config would score
    other rows than the program."""
    lifted = _lifted(tmp_path, "held-out-rows")
    take = dataset_layers(lifted.program.eval_dataset).take
    assert _refused(lifted, _with_eval_rows(lifted.program, replace(take, rows=500)))


@pytest.mark.parametrize(
    "layer,changed",
    [("render", {"train_on": "all"}), ("tokenize", {"add_bos": False}), ("truncate", {"max_len": 7})],
    ids=["render", "tokenize", "truncate"],
)
def test_refused_term_evaluation_rendered_another_way(tmp_path, layer, changed):
    """Catches an evaluation dataset emitted with the training dataset's
    rendering when the term gives it its own: NeMo RL has one for both."""
    lifted = _lifted(tmp_path, "validation-mapping")
    assert _refused(lifted, _with_eval_layer(lifted.program, layer, **changed))


@pytest.mark.parametrize("changed", [{"size": 32}, {"seed": 8}], ids=["size", "seed"])
def test_refused_term_held_out_part_of_another_split(tmp_path, changed):
    """Catches the held-out part of a split the training dataset does not make
    emitted as the training class's own held-out rows."""
    lifted = _lifted(tmp_path, "held-out-rows")
    layers = dataset_layers(lifted.program.eval_dataset)
    other = replace(layers.take, inner=replace(layers.holdout, **changed))
    assert _refused(lifted, _with_eval_rows(lifted.program, other))


def test_refused_term_own_evaluation_source_beside_held_out_rows(tmp_path):
    """Catches a data.validation mapping written beside a training class that
    holds rows out: NeMo RL would score the two concatenated."""
    lifted = _lifted(tmp_path, "held-out-rows")
    assert _refused(lifted, _with_eval_rows(lifted.program, ir.FileSource("/v.jsonl")))


@pytest.mark.parametrize(
    "source", [ir.FileSource("/a.parquet"), ir.FileSource("/data/rows"), ir.HubSource("org/set")], ids=lambda s: s.path
)
def test_refused_term_messages_column_the_openai_format_class_cannot_read(tmp_path, source):
    """Catches a messages column of a Hugging Face dataset, or of a file of
    another format, emitted as the openai_format class: that class reads its
    path as JSON."""
    lifted = _lifted(tmp_path, "no-evaluation-set")
    program = _with_conversations(lifted.program, ir.Conversations(ir.MessagesColumn("messages", None), source))
    assert _refused(lifted, program)
    readable = ir.Conversations(ir.MessagesColumn("messages", None), ir.FileSource("/a.json"))
    assert not _refused(lifted, _with_conversations(lifted.program, readable))


def test_round_trip_writes_no_loader_flag_for_a_json_file(tmp_path):
    """Catches the line-by-line loader asked for a .json file, which may be
    one document: NeMo RL would fail to parse it."""
    lifted = _lift(tmp_path, {**OPENAI, "data_path": "/a.json"}, {})
    emitted, report = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    assert "use_preserving_dataset" not in yaml.safe_load(emitted.yaml_text)["data"]["train"]


def test_refused_term_cap_of_no_rows(tmp_path):
    """Catches Take(0) written as val_batches 0, which the framework reads as every row."""
    lifted = _lifted(tmp_path, "held-out-rows")
    take = dataset_layers(lifted.program.eval_dataset).take
    assert _refused(lifted, _with_eval_rows(lifted.program, replace(take, rows=0)))
