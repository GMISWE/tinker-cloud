"""The training dataset in the term: its source, the step from a row to a
conversation, and the rows held out."""

from dataclasses import fields

import pytest
import yaml

from lift import ir
from lift.emit import EMIT_PIPELINE, emit_registry
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass
from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import DATA_FILE_SUFFIXES, LiftError, elaborate_sft, load_config
from lift.frontends.nemo_rl_dataset_test import SHIPPED, _ledger, _lift
from lift.pass_manager import PassManager
from lift.passes import default_registry
from lift.dataset import dataset_layers

RESPONSE_FILE = {"dataset_name": "ResponseDataset", "data_path": "/a.jsonl"}
RESPONSE_HUB = {"dataset_name": "ResponseDataset", "data_path": "org/set"}
OPENMATH = {"dataset_name": "OpenMathInstruct-2"}


def _layers(tmp_path, train: dict):
    lifted = _lift(tmp_path, train, {})
    assert lifted.unmapped == []
    return dataset_layers(lifted.program.train_dataset)


def _hash(tmp_path, train: dict) -> str:
    return _lift(tmp_path, train, {}).program.hash


def _same(node: ir.Node, expected: ir.Node) -> bool:
    """Equal apart from provenance, which == compares and the hash does not."""
    return node.hash == expected.hash


# --- the source ----------------------------------------------------------------


def test_squad_source_is_the_hub_dataset_its_class_reads(tmp_path):
    """Catches the class name kept as the source: `squad` names no dataset a
    tinker recipe can load; the class reads rajpurkar/squad."""
    assert _same(_layers(tmp_path, {"dataset_name": "squad"}).source, ir.HubSource("rajpurkar/squad", None, "train"))
    with_split = _layers(tmp_path, {"dataset_name": "squad", "split": "validation"}).source
    assert _same(with_split, ir.HubSource("rajpurkar/squad", None, "validation"))


def test_openmathinstruct2_source_defaults_to_the_class_split(tmp_path):
    """Catches `train` taken as every class's default split: this class
    defaults to train_1M, a fifth of the rows of train."""
    assert _same(_layers(tmp_path, OPENMATH).source, ir.HubSource("nvidia/OpenMathInstruct-2", None, "train_1M"))
    chosen = _layers(tmp_path, {**OPENMATH, "split": "train_2M"}).source
    assert _same(chosen, ir.HubSource("nvidia/OpenMathInstruct-2", None, "train_2M"))


@pytest.mark.parametrize("suffix", DATA_FILE_SUFFIXES)
def test_response_dataset_source_with_a_file_suffix_is_a_file(tmp_path, suffix):
    """Catches a suffix NeMo RL loads as one local file read as a Hugging Face
    path. The path does not exist here: the front-end must not open it."""
    path = f"/no/such/dir/rows{suffix}"
    assert _same(_layers(tmp_path, {"dataset_name": "ResponseDataset", "data_path": path}).source, ir.FileSource(path))


def test_response_dataset_source_without_a_file_suffix_is_a_hub_dataset(tmp_path):
    """Catches the subset or the split dropped from a Hugging Face source, and
    a missing local directory of that name treated as an error."""
    source = _layers(tmp_path, {**RESPONSE_HUB, "subset": "cfg", "split": "dev"}).source
    assert _same(source, ir.HubSource("org/set", "cfg", "dev"))
    assert _same(_layers(tmp_path, RESPONSE_HUB).source, ir.HubSource("org/set", None, "train"))
    assert _same(_layers(tmp_path, {**RESPONSE_HUB, "data_path": "/no/such/dir"}).source, ir.HubSource("/no/such/dir"))


# --- the config name -----------------------------------------------------------


def test_subset_of_a_hub_dataset_is_part_of_the_program(tmp_path):
    """Catches the config name left out of the term: two configs that train on
    two configs of one Hugging Face dataset had one program hash."""
    first = _lift(tmp_path, {**RESPONSE_HUB, "subset": "a"}, {})
    second = _lift(tmp_path, {**RESPONSE_HUB, "subset": "b"}, {})
    assert first.unmapped == [] and second.unmapped == []
    assert first.program.hash != second.program.hash


def test_an_empty_subset_is_no_subset(tmp_path):
    """Catches "" stored as a config name: NeMo RL tests the subset of a
    Hugging Face path for truth, so the config runs as the one without the key."""
    assert _hash(tmp_path, {**RESPONSE_HUB, "subset": ""}) == _hash(tmp_path, RESPONSE_HUB)
    assert _hash(tmp_path, {**RESPONSE_HUB, "subset": None}) == _hash(tmp_path, RESPONSE_HUB)
    assert _hash(tmp_path, {**RESPONSE_FILE, "subset": None}) == _hash(tmp_path, RESPONSE_FILE)


def test_a_default_beside_a_train_value_stays_in_the_profile(tmp_path):
    """Catches a data.default value overwritten with None when the key is
    asked for twice: the validation dataset, which reads the default, lost it."""
    lifted = _lift(tmp_path, {**RESPONSE_FILE, "split_validation_size": 0.1}, {"split_validation_size": 0.2})
    assert lifted.profile["data.default.split_validation_size"] == 0.2
    assert [entry.key for entry in lifted.ledger].count("data.default.split_validation_size") == 1


def test_subset_on_squad_is_inert(tmp_path):
    """Catches a key the class drops read into the term, or left unknown: the
    squad class takes the subset in **kwargs and never reads it."""
    with_subset = _lift(tmp_path, {"dataset_name": "squad", "subset": "zz"}, {})
    assert with_subset.unmapped == []
    assert _ledger(with_subset)["data.train.subset"][0] == KnobClass.EXECUTION
    assert with_subset.program.hash == _hash(tmp_path, {"dataset_name": "squad"})


# --- the row mapping -----------------------------------------------------------


def test_response_dataset_mapping_is_two_fields_unless_rows_have_messages(tmp_path):
    """Catches the field names left in the ledger only, the class defaults
    lost, and the messages-column rule of this class dropped."""
    default = _layers(tmp_path, RESPONSE_FILE).conversations.mapping
    assert _same(default, ir.PromptResponse("input", "output", messages_column_wins=True))
    chosen = _layers(tmp_path, {**RESPONSE_FILE, "input_key": "q", "output_key": "a"}).conversations.mapping
    assert _same(chosen, ir.PromptResponse("q", "a", messages_column_wins=True))


def test_openmathinstruct2_mapping_never_looks_for_messages(tmp_path):
    """Catches this class given ResponseDataset's rule: it maps problem and
    its output field on every row, with no messages branch."""
    default = _layers(tmp_path, OPENMATH).conversations.mapping
    assert _same(default, ir.PromptResponse("problem", "expected_answer", messages_column_wins=False))
    chosen = _layers(tmp_path, {**OPENMATH, "output_key": "generated_solution"}).conversations.mapping
    assert _same(chosen, ir.PromptResponse("problem", "generated_solution", messages_column_wins=False))


def test_openmathinstruct2_mapping_ignores_input_key(tmp_path):
    """Catches input_key read into the term for a class that fixes the input
    field: the config would hash apart from the one NeMo RL runs alike."""
    with_key = _lift(tmp_path, {**OPENMATH, "input_key": "q"}, {})
    assert _ledger(with_key)["data.train.input_key"][0] == KnobClass.EXECUTION
    assert with_key.program.hash == _hash(tmp_path, OPENMATH)


def test_squad_mapping_is_named(tmp_path):
    """Catches the squad class's fixed three-turn mapping written as a
    two-field mapping, which would drop its system turn."""
    assert isinstance(_layers(tmp_path, {"dataset_name": "squad"}).conversations.mapping, ir.NamedMapping)


@pytest.mark.parametrize("train", [RESPONSE_FILE, OPENMATH])
def test_mapping_output_key_changes_the_program(tmp_path, train):
    """Catches the hash hole this node closes: two configs that train on two
    different answer fields had one program hash."""
    assert _hash(tmp_path, {**train, "output_key": "x"}) != _hash(tmp_path, {**train, "output_key": "y"})


# --- the held-out rows ---------------------------------------------------------


@pytest.mark.parametrize("train", [RESPONSE_FILE, OPENMATH])
def test_holdout_is_in_the_training_dataset(tmp_path, train):
    """Catches the split size left a ledger note: the rows it removes from
    training were not in the term."""
    lifted = _lift(tmp_path, {**train, "split_validation_size": 0.1, "seed": 7}, {})
    holdout = dataset_layers(lifted.program.train_dataset).holdout
    assert (holdout.size, holdout.seed, holdout.part) == (0.1, 7, ir.HoldoutPart.TRAIN)
    assert _ledger(lifted)["data.train.split_validation_size"] == (KnobClass.PROGRAM, 0.1)
    default_seed = _layers(tmp_path, {**train, "split_validation_size": 0.1}).holdout
    assert default_seed.seed == 42


def test_holdout_of_openmathinstruct2_defaults_to_five_percent(tmp_path):
    """Catches the class default lost: a config that names no size still
    trains on 95% of the rows."""
    holdout = _layers(tmp_path, OPENMATH).holdout
    assert (holdout.size, holdout.seed) == (0.05, 42)


@pytest.mark.parametrize("train", [RESPONSE_FILE, OPENMATH])
def test_holdout_size_and_seed_change_the_program(tmp_path, train):
    """Catches the second hash hole: two configs that hold out different rows
    had one program hash."""
    base = _hash(tmp_path, {**train, "split_validation_size": 0.1, "seed": 7})
    assert _hash(tmp_path, {**train, "split_validation_size": 0.2, "seed": 7}) != base
    assert _hash(tmp_path, {**train, "split_validation_size": 0.1, "seed": 8}) != base


@pytest.mark.parametrize("size", [0, 0.0, -1, float("nan")])
def test_holdout_absent_when_the_size_is_not_above_zero(tmp_path, size):
    """Catches a node for a split NeMo RL does not make (it splits only above
    0), and a seed that changes the program, or a null seed that is refused,
    when nothing is split and the seed is never read."""
    none = _lift(tmp_path, {**RESPONSE_FILE, "split_validation_size": size, "seed": 7}, {})
    assert dataset_layers(none.program.train_dataset).holdout is None
    assert none.program.hash == _hash(tmp_path, {**RESPONSE_FILE, "split_validation_size": size, "seed": 8})
    assert none.program.hash == _hash(tmp_path, {**RESPONSE_FILE, "split_validation_size": size, "seed": None})
    assert none.program.hash == _hash(tmp_path, RESPONSE_FILE)


def test_holdout_size_of_one_or_more_is_a_row_count(tmp_path):
    """Catches 256.0 kept as a fraction: NeMo RL turns a size of 1 or more
    into an integer row count."""
    as_float = _layers(tmp_path, {**RESPONSE_FILE, "split_validation_size": 256.0}).holdout
    assert as_float.size == 256 and isinstance(as_float.size, int)
    assert _hash(tmp_path, {**RESPONSE_FILE, "split_validation_size": 256.0}) == _hash(
        tmp_path, {**RESPONSE_FILE, "split_validation_size": 256}
    )


def test_holdout_keys_on_squad_are_inert(tmp_path):
    """Catches a split read for a class that never splits: the squad class
    drops both keys."""
    with_keys = _lift(tmp_path, {"dataset_name": "squad", "split_validation_size": 0.1, "seed": 7}, {})
    assert _ledger(with_keys)["data.train.split_validation_size"][0] == KnobClass.EXECUTION
    assert dataset_layers(with_keys.program.train_dataset).holdout is None
    assert with_keys.program.hash == _hash(tmp_path, {"dataset_name": "squad"})


def test_holdout_has_no_method_field():
    """Catches a field that says how the rows are split: the two frameworks'
    methods give the same rows, so the node has one meaning."""
    assert [field.name for field in fields(ir.Holdout)] == ["size", "seed", "part", "inner", "loc"]


# --- what the table does not hold ----------------------------------------------


def _both_emitters_stop(lifted) -> bool:
    _, recipe = PassManager(EMIT_PIPELINE, emit_registry()).run(lifted.program)
    native_pass = EmitNativeNemoRLPass(profile=lifted.profile, assets=lifted.assets)
    _, native = PassManager(native_pass.name, default_registry() | {native_pass.name: native_pass}).run(lifted.program)
    return recipe.stopped and native.stopped


@pytest.mark.parametrize("name", ["GSM8K", "my_pkg.MyDataset"])
def test_hole_for_a_dataset_class_outside_the_table(tmp_path, name):
    """Catches an unknown class lifted to a source by its name with a clean
    ledger: its rows and its mapping are not known, and the emitters would
    write a dataset that is not the one trained on."""
    lifted = _lift(tmp_path, {"dataset_name": name}, {})
    assert [hole.kind for hole in ir.holes(lifted.program)] == [ir.HoleKind.UNKNOWN, ir.HoleKind.UNKNOWN]
    assert _ledger(lifted)["data.train.dataset_name"] == (KnobClass.UNKNOWN, name)
    assert _both_emitters_stop(lifted)


def test_hole_for_a_list_of_datasets(tmp_path):
    """Catches a list under data.train read as one mapping (a crash, or the
    first dataset alone): NeMo RL concatenates the list."""
    lifted = _lift(tmp_path, [{"dataset_name": "squad"}, {"dataset_name": "squad", "split": "validation"}], {})
    assert [hole.kind for hole in ir.holes(lifted.program)] == [ir.HoleKind.UNKNOWN, ir.HoleKind.UNKNOWN]
    assert [entry.key for entry in lifted.unmapped][0] == "data.train"
    assert _both_emitters_stop(lifted)


def test_hole_leaves_a_null_validation_known(tmp_path):
    """Catches a null data.validation reported as a second unknown knob beside
    the dataset class that is the one blocker."""
    config = load_config(SHIPPED)
    config["data"].update(train={"dataset_name": "GSM8K"}, validation=None)
    config["logger"] = {"log_dir": "logs"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    assert [entry.key for entry in elaborate_sft(str(path)).unmapped] == ["data.train.dataset_name"]


# --- configs NeMo RL cannot load -----------------------------------------------


@pytest.mark.parametrize(
    "train,key",
    [
        ({"dataset_name": "ResponseDataset"}, "data.train.data_path"),
        ({**RESPONSE_FILE, "subset": "x"}, "data.train.subset"),
        ({**RESPONSE_FILE, "subset": ""}, "data.train.subset"),
        ({**OPENMATH, "split": ""}, "data.train.split"),
        ({**RESPONSE_FILE, "split_validation_size": 0.1, "seed": "7"}, "data.train.seed"),
        ({**RESPONSE_FILE, "split_validation_size": 0.1, "seed": 1.7}, "data.train.seed"),
        ({**RESPONSE_FILE, "split_validation_size": True}, "data.train.split_validation_size"),
        ({**RESPONSE_FILE, "split": "validation"}, "data.train.split"),
        ({**OPENMATH, "split": "test"}, "data.train.split"),
        ({**OPENMATH, "split": None}, "data.train.split"),
        ({"dataset_name": "squad", "split": None}, "data.train.split"),
        ({**RESPONSE_FILE, "split_validation_size": "0.1"}, "data.train.split_validation_size"),
        ({**RESPONSE_FILE, "split_validation_size": None}, "data.train.split_validation_size"),
        ({**OPENMATH, "split_validation_size": None}, "data.train.split_validation_size"),
        ({**RESPONSE_FILE, "split_validation_size": 0.1, "seed": None}, "data.train.seed"),
        ({**RESPONSE_FILE, "input_key": None}, "data.train.input_key"),
        ({**RESPONSE_FILE, "output_key": None}, "data.train.output_key"),
        ({**OPENMATH, "output_key": None}, "data.train.output_key"),
    ],
)
def test_refused_config_names_the_key_at_fault(tmp_path, train, key):
    """Catches a config NeMo RL fails to load, or loads with an unseeded
    split, lifted with a clean ledger: a class default stood in for a null,
    or a split the dataset lacks went into the source."""
    with pytest.raises(LiftError) as raised:
        _lift(tmp_path, train, {})
    assert key in str(raised.value)


def test_refused_config_names_a_key_set_in_data_default(tmp_path):
    """Catches an error that blames data.train for a value data.default set."""
    with pytest.raises(LiftError, match=r"data\.default\.split"):
        _lift(tmp_path, {"dataset_name": "OpenMathInstruct-2"}, {"split": "test"})


def test_a_null_split_of_response_dataset_is_its_default(tmp_path):
    """Catches the null-split refusal spread to the class whose own default is
    null: NeMo RL then reads the train split."""
    assert _hash(tmp_path, {**RESPONSE_HUB, "split": None}) == _hash(tmp_path, {**RESPONSE_HUB, "split": "train"})


# --- names ---------------------------------------------------------------------


def test_public_names_of_the_dataset_nodes():
    """Catches a node renamed or a mapping added without its name being
    decided, and a node of a later phase or a rejected design arriving."""
    for name in ("HubSource", "FileSource", "Conversations", "MessagesColumn", "PromptResponse", "NamedMapping", "Holdout"):
        assert name in ir.__all__ and isinstance(getattr(ir, name), type)
    assert set(ir.RowMapping.__args__) == {ir.MessagesColumn, ir.PromptResponse, ir.NamedMapping}
    assert {"train_dataset", "eval_dataset"} <= {field.name for field in fields(ir.Program)}
    for later in ("Concat", "Interleave", "DiskSource"):
        assert not hasattr(ir, later)
