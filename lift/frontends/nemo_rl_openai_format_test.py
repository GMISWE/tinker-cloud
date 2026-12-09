"""NeMo RL's openai_format class in the term: the messages column and the
tools column."""

from dataclasses import fields

import pytest

from lift import ir
from lift.dataset import dataset_layers
from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import LiftError
from lift.frontends.nemo_rl_dataset_test import _ledger, _lift

OPENAI = {"dataset_name": "openai_format", "data_path": "/a.jsonl"}


def _conversations(tmp_path, train: dict, default: dict | None = None) -> ir.Conversations:
    lifted = _lift(tmp_path, train, default or {})
    assert lifted.unmapped == []
    return dataset_layers(lifted.program.train_dataset).conversations


def _hash(tmp_path, train: dict, default: dict | None = None) -> str:
    return _lift(tmp_path, train, default or {}).program.hash


def test_openai_format_lifts_to_the_messages_column_of_a_file(tmp_path):
    """Catches the class left a hole, its two key defaults lost, and a
    held-out split invented for a class that makes none."""
    default = _conversations(tmp_path, OPENAI)
    assert default.hash == ir.Conversations(ir.MessagesColumn("messages", "tools"), ir.FileSource("/a.jsonl")).hash
    chosen = _conversations(tmp_path, {**OPENAI, "chat_key": "chat", "tool_key": None})
    assert chosen.hash == ir.Conversations(ir.MessagesColumn("chat", None), ir.FileSource("/a.jsonl")).hash
    held_out = _lift(tmp_path, {**OPENAI, "split_validation_size": 0.1}, {})
    assert not [node for node in ir.walk(held_out.program) if isinstance(node, ir.Holdout)]


def test_openai_format_drops_the_keys_of_the_other_classes(tmp_path):
    """Catches a key the class takes in **kwargs read into the term, or left unknown."""
    other = {"split": "dev", "subset": "cfg", "split_validation_size": 0.1, "seed": 7}
    lifted = _lift(tmp_path, {**OPENAI, **other}, {})
    assert lifted.unmapped == []
    assert [_ledger(lifted)[f"data.train.{key}"][0] for key in other] == [KnobClass.EXECUTION] * 4
    assert lifted.program.hash == _hash(tmp_path, OPENAI)


@pytest.mark.parametrize("key", ["tool_key", "chat_key"])
def test_openai_format_column_names_change_the_program(tmp_path, key):
    """Catches a column name outside the hash: two configs that read other
    conversations, or give the template other tools, were one program."""
    assert _hash(tmp_path, {**OPENAI, key: "x"}) != _hash(tmp_path, {**OPENAI, key: "y"})
    assert _hash(tmp_path, {**OPENAI, "tool_key": None}) != _hash(tmp_path, OPENAI)


@pytest.mark.parametrize("key", ["system_key", "system_prompt"])
@pytest.mark.parametrize("where", ["train", "default"])
def test_openai_format_with_a_system_message_is_a_hole(tmp_path, key, where):
    """Catches a config whose class puts a system message before every
    conversation lifted as the column alone."""
    train, default = ({**OPENAI, key: "sys"}, {}) if where == "train" else (OPENAI, {key: "sys"})
    lifted = _lift(tmp_path, train, default)
    assert isinstance(lifted.program.train_dataset.inner.inner.inner.inner, ir.Hole)
    assert _ledger(lifted)[f"data.{where}.{key}"] == (KnobClass.UNKNOWN, "sys")


@pytest.mark.parametrize("key", ["system_key", "system_prompt"])
def test_openai_format_null_over_a_default_system_message_is_unset(tmp_path, key):
    """Catches the default read past an explicit null: NeMo RL fills a
    default only for an absent key."""
    lifted = _lift(tmp_path, {**OPENAI, key: None}, {key: "sys"})
    assert lifted.unmapped == []
    assert lifted.program.hash == _hash(tmp_path, OPENAI)


@pytest.mark.parametrize("flag", [{"use_preserving_dataset": True}, {"use_preserving_dataset": False}, {}])
def test_openai_format_loader_flag_is_an_execution_knob(tmp_path, flag):
    """Catches the flag in the hash or made a hole: both loaders give the
    file's rows, and the class's own warning asks for the flag with tools."""
    lifted = _lift(tmp_path, {**OPENAI, **flag}, {})
    assert lifted.unmapped == []
    assert _ledger(lifted)["data.train.use_preserving_dataset"][0] == KnobClass.EXECUTION
    assert lifted.program.hash == _hash(tmp_path, OPENAI)


def test_openai_format_without_a_data_path_raises(tmp_path):
    """Catches a config the class cannot be built from lifted to a file named None."""
    with pytest.raises(LiftError, match=r"data\.train\.data_path"):
        _lift(tmp_path, {"dataset_name": "openai_format"}, {})


def test_openai_format_file_that_is_not_json_by_its_suffix_is_a_hole(tmp_path):
    """Catches a file the class reads as JSON lifted as a file of the format
    its suffix names."""
    lifted = _lift(tmp_path, {**OPENAI, "data_path": "/a.parquet"}, {})
    assert [entry.key for entry in lifted.unmapped] == ["data.train.data_path"]
    assert len(ir.holes(lifted.program.train_dataset)) == 1


def test_messages_column_has_two_fields():
    """Catches a third field for the loader flag, or the tools column dropped."""
    assert [field.name for field in fields(ir.MessagesColumn)] == ["column", "tools_column", "loc"]


def test_openai_format_empty_system_prompt_is_unset(tmp_path):
    """Catches "" read as a system message: the class tests the prompt for
    truth and adds none."""
    lifted = _lift(tmp_path, {**OPENAI, "system_prompt": ""}, {})
    assert lifted.unmapped == []
    assert lifted.program.hash == _hash(tmp_path, OPENAI)
