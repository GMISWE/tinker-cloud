"""The evaluation dataset in the term: its rows, the cap on them, and when
the run scores them."""

from dataclasses import fields

import pytest

from lift import ir
from lift.dataset import dataset_layers
from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import LiftError
from lift.frontends.nemo_rl_dataset_test import _ledger, _lift
from lift.frontends.nemo_rl_source_test import _both_emitters_stop

RESPONSE_FILE = {"dataset_name": "ResponseDataset", "data_path": "/a.jsonl"}
HELD_OUT = {**RESPONSE_FILE, "split_validation_size": 64, "seed": 7}
SQUAD = {"dataset_name": "squad"}
SQUAD_VALIDATION = {"dataset_name": "squad", "split": "validation"}
EVERY_ROW = {"val_batches": 0}
TIMING_KEYS = ("sft.val_period", "sft.val_at_start", "sft.val_at_end")


def _eval_layers(lifted):
    assert lifted.unmapped == []
    return dataset_layers(lifted.program.eval_dataset)


# --- the rows ------------------------------------------------------------------


def test_eval_dataset_of_held_out_rows_is_the_other_part_of_the_split(tmp_path):
    """Catches the held-out rows left out of the term, written as the training
    part, or given a batch layer: the term then says nothing of what the run
    observes, or says it is batched like training."""
    lifted = _lift(tmp_path, HELD_OUT, {}, sft=EVERY_ROW)
    train, evaluated = dataset_layers(lifted.program.train_dataset), _eval_layers(lifted)
    assert isinstance(lifted.program.eval_dataset, ir.Truncate)
    assert not [node for node in ir.walk(lifted.program.eval_dataset) if isinstance(node, ir.Batches)]
    held_out = ir.Holdout(64, 7, ir.HoldoutPart.HELD_OUT, ir.FileSource("/a.jsonl"))
    assert evaluated.conversations.hash == ir.Conversations(train.conversations.mapping, held_out).hash
    assert train.holdout.hash == ir.Holdout(64, 7, ir.HoldoutPart.TRAIN, ir.FileSource("/a.jsonl")).hash
    for layer in ("truncate", "tokenize", "render"):
        own = {field.name for field in fields(getattr(train, layer))} - {"inner", "loc"}
        assert all(getattr(getattr(evaluated, layer), name) == getattr(getattr(train, layer), name) for name in own)


@pytest.mark.parametrize("validation", [SQUAD_VALIDATION, [SQUAD_VALIDATION]], ids=["mapping", "list-of-one"])
def test_eval_dataset_of_a_validation_mapping_is_its_own_source(tmp_path, validation):
    """Catches data.validation left an execution knob, and a list of one read
    as several sets: the dataset the run scores was not in the term."""
    evaluated = _eval_layers(_lift(tmp_path, SQUAD, {}, validation=validation, sft=EVERY_ROW))
    expected = ir.Conversations(ir.NamedMapping("nemo_rl.squad"), ir.HubSource("rajpurkar/squad", None, "validation"))
    assert evaluated.conversations.hash == expected.hash


def test_eval_dataset_of_a_validation_mapping_reads_data_default(tmp_path):
    """Catches the validation mapping read without data.default: its dataset
    class and its field names, set once for both datasets, were lost."""
    lifted = _lift(
        tmp_path,
        {"data_path": "/a.jsonl"},
        {"dataset_name": "ResponseDataset", "input_key": "q"},
        validation={"data_path": "/v.jsonl"},
        sft=EVERY_ROW,
    )
    expected = ir.Conversations(ir.PromptResponse("q", "output", messages_column_wins=True), ir.FileSource("/v.jsonl"))
    assert _eval_layers(lifted).conversations.hash == expected.hash


def test_eval_dataset_of_a_validation_class_that_holds_rows_out_is_its_training_part(tmp_path):
    """Catches the class's own split dropped from the evaluation dataset: NeMo
    RL scores the rows left after it, not the whole file."""
    validation = {"dataset_name": "ResponseDataset", "data_path": "/v.jsonl", "split_validation_size": 16, "seed": 3}
    evaluated = _eval_layers(_lift(tmp_path, SQUAD, {}, validation=validation, sft=EVERY_ROW))
    assert evaluated.holdout.hash == ir.Holdout(16, 3, ir.HoldoutPart.TRAIN, ir.FileSource("/v.jsonl")).hash


@pytest.mark.parametrize("validation", [None, []], ids=["null", "empty-list"])
def test_eval_dataset_is_none_without_an_evaluation_set(tmp_path, validation):
    """Catches an empty list read as a dataset or as several: NeMo RL loops
    over it and scores nothing."""
    lifted = _lift(tmp_path, SQUAD, {}, validation=validation)
    assert lifted.unmapped == []
    assert lifted.program.eval_dataset is None


def test_eval_dataset_default_key_the_validation_mapping_reads_is_a_program_knob(tmp_path):
    """Catches a data.default key called inert because data.train sets its
    own: the validation mapping reads the default, and it decides the rows scored."""
    lifted = _lift(tmp_path, {**SQUAD, "split": "train"}, {"split": "validation"}, validation=SQUAD, sft=EVERY_ROW)
    assert _ledger(lifted)["data.default.split"] == (KnobClass.PROGRAM, "validation")
    assert _eval_layers(lifted).source.split == "validation"
    assert dataset_layers(lifted.program.train_dataset).source.split == "train"


def test_eval_dataset_split_changes_the_program(tmp_path):
    """Catches the evaluation dataset left out of the program hash: two runs
    that score different rows were one program."""
    first = _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft=EVERY_ROW)
    second = _lift(tmp_path, SQUAD, {}, validation={**SQUAD, "split": "train"}, sft=EVERY_ROW)
    assert first.program.hash != second.program.hash


def test_eval_dataset_batch_size_is_an_execution_knob(tmp_path):
    """Catches the evaluation batch size in the hash when every row is scored:
    the number reported is a mean over the rows' tokens, whatever the batches."""
    small = _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft={**EVERY_ROW, "val_global_batch_size": 32})
    large = _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft={**EVERY_ROW, "val_global_batch_size": 64})
    assert small.program.hash == large.program.hash
    assert _ledger(small)["sft.val_global_batch_size"] == (KnobClass.EXECUTION, 32)


# --- the cap -------------------------------------------------------------------


def test_take_caps_the_rows_scored(tmp_path):
    """Catches the cap left in the ledger, counted in batches, or put outside
    the split: the term then scores other rows than the run."""
    held_out = _eval_layers(_lift(tmp_path, HELD_OUT, {}, sft={"val_batches": 4, "val_global_batch_size": 128}))
    assert held_out.take.rows == 512 and held_out.take.inner is held_out.holdout
    own = _eval_layers(_lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft={"val_batches": 2}))
    assert own.take.rows == 64 and own.take.inner is own.source


def test_take_defaults_to_eight_batches_of_thirty_two_rows(tmp_path):
    """Catches an unset cap read as no cap: NeMo RL then scores 8 batches of 32 rows."""
    lifted = _lift(tmp_path, HELD_OUT, {}, drop=("sft.val_batches", "sft.val_global_batch_size"))
    assert _eval_layers(lifted).take.rows == 256


@pytest.mark.parametrize("val_batches", [0, -1])
def test_take_absent_when_val_batches_is_not_above_zero(tmp_path, val_batches):
    """Catches a cap of zero rows for the value that means every row."""
    assert _eval_layers(_lift(tmp_path, HELD_OUT, {}, sft={"val_batches": val_batches})).take is None


def test_take_rows_change_the_program_and_their_factors_do_not(tmp_path):
    """Catches the hash hole (two runs that score different rows, one hash)
    and its opposite (the batch size in the hash beside the row count)."""

    def lifted(val_batches, batch_size):
        return _lift(tmp_path, HELD_OUT, {}, sft={"val_batches": val_batches, "val_global_batch_size": batch_size})

    assert lifted(8, 32).program.hash != lifted(4, 32).program.hash
    assert lifted(8, 32).program.hash == lifted(4, 64).program.hash
    assert _ledger(lifted(8, 32))["sft.val_batches"][0] == KnobClass.PROGRAM


def test_take_has_two_fields_and_is_never_in_the_training_dataset(tmp_path):
    """Catches a field that says how the rows are chosen, and the evaluation
    cap applied to the rows the run trains on."""
    assert [field.name for field in fields(ir.Take)] == ["rows", "inner", "loc"]
    lifted = _lift(tmp_path, HELD_OUT, {}, sft={"val_batches": 4})
    assert not [node for node in ir.walk(lifted.program.train_dataset) if isinstance(node, ir.Take)]


# --- when the run scores -------------------------------------------------------


@pytest.mark.parametrize("val_period,eval_every", [(5, 5), (0, None), (-1, None)])
def test_timing_eval_every_is_the_val_period(tmp_path, val_period, eval_every):
    """Catches a period of 0 or below written as a step count."""
    lifted = _lift(tmp_path, HELD_OUT, {}, sft={"val_period": val_period})
    assert lifted.program.checkpoints.eval_every == eval_every


def test_timing_defaults_are_the_frameworks(tmp_path):
    """Catches an unset period read as never (the framework scores every 10
    steps), and the two flags' defaults swapped or dropped."""
    lifted = _lift(tmp_path, HELD_OUT, {}, drop=("sft.val_period", "sft.val_at_start", "sft.val_at_end"))
    checkpoints = lifted.program.checkpoints
    assert (checkpoints.eval_every, checkpoints.eval_at_start, checkpoints.eval_at_end) == (10, True, False)


def test_timing_flags_are_in_the_checkpoints(tmp_path):
    """Catches the two flags left ledger entries: a run that scores once
    before training could not be told from one that never scores."""
    lifted = _lift(tmp_path, HELD_OUT, {}, sft={"val_at_start": False, "val_at_end": True})
    assert (lifted.program.checkpoints.eval_at_start, lifted.program.checkpoints.eval_at_end) == (False, True)


@pytest.mark.parametrize(
    "changed", [{"val_period": 6}, {"val_at_start": False}, {"val_at_end": True}], ids=lambda changed: next(iter(changed))
)
def test_timing_keys_change_the_program_with_an_evaluation_set(tmp_path, changed):
    """Catches a timing key outside the hash, or recorded as a transform:
    two runs that observe at different steps were one program."""
    base = _lift(tmp_path, HELD_OUT, {}, sft={"val_period": 5})
    other = _lift(tmp_path, HELD_OUT, {}, sft={"val_period": 5, **changed})
    assert base.program.hash != other.program.hash
    ledger = _ledger(base)
    assert [ledger[key][0] for key in TIMING_KEYS] == [KnobClass.PROGRAM] * 3
    assert KnobClass.TRANSFORM not in {klass for key, (klass, _) in ledger.items() if key.startswith("sft.val_")}


def test_timing_evaluation_set_that_nothing_scores_is_no_eval_dataset(tmp_path):
    """Catches a dataset kept in the term that the run never reads: two runs
    that compute and observe the same differed by it."""
    unscored = {"val_period": 0, "val_at_start": False, "val_at_end": False}
    with_set = _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft=unscored)
    assert with_set.unmapped == []
    assert with_set.program.eval_dataset is None
    assert with_set.program.hash == _lift(tmp_path, SQUAD, {}).program.hash
    assert _lift(tmp_path, HELD_OUT, {}, sft=unscored).program.eval_dataset is None


@pytest.mark.parametrize(
    "changed",
    [{"val_period": -1}, {"val_at_start": False}, {"val_at_end": True}, {"val_batches": 3}],
    ids=lambda changed: next(iter(changed)),
)
def test_timing_keys_are_execution_knobs_without_an_evaluation_set(tmp_path, changed):
    """Catches a timing key in the hash of a run that has nothing to score."""
    base, other = _lift(tmp_path, SQUAD, {}), _lift(tmp_path, SQUAD, {}, sft=changed)
    assert base.program.hash == other.program.hash
    ledger = _ledger(other)
    assert [ledger[key][0] for key in (*TIMING_KEYS, "sft.val_batches")] == [KnobClass.EXECUTION] * 4


# --- what the term cannot hold -------------------------------------------------


@pytest.mark.parametrize(
    "train,validation",
    [(HELD_OUT, SQUAD_VALIDATION), (SQUAD, [SQUAD_VALIDATION, {**SQUAD, "split": "train"}])],
    ids=["held-out-and-a-mapping", "list-of-two"],
)
def test_hole_for_several_evaluation_sets(tmp_path, train, validation):
    """Catches several sets lifted as the first of them: NeMo RL scores their
    concatenation, and the term would name other rows."""
    lifted = _lift(tmp_path, train, {}, validation=validation)
    assert isinstance(lifted.program.eval_dataset, ir.Hole)
    assert lifted.program.eval_dataset.kind == ir.HoleKind.UNKNOWN
    assert _ledger(lifted)["data.validation"][0] == KnobClass.UNKNOWN
    assert ir.holes(lifted.program.train_dataset) == ()
    assert _both_emitters_stop(lifted)


def test_hole_as_the_eval_dataset_of_a_training_dataset_that_is_a_hole(tmp_path):
    """Catches None for the evaluation of an unknown training class: whether
    that class holds rows out is not known."""
    lifted = _lift(tmp_path, {"dataset_name": "GSM8K"}, {})
    assert isinstance(lifted.program.eval_dataset, ir.Hole)
    assert lifted.program.eval_dataset.kind == ir.HoleKind.UNKNOWN


@pytest.mark.parametrize("drop", [(), ("sft.val_period",)], ids=["set", "by-default"])
def test_refused_config_with_a_period_and_no_evaluation_set(tmp_path, drop):
    """Catches a config NeMo RL stops on at its first validation lifted with a
    clean ledger."""
    with pytest.raises(LiftError, match=r"sft\.val_period"):
        _lift(tmp_path, SQUAD, {}, sft={} if drop else {"val_period": 5}, drop=drop)


@pytest.mark.parametrize("key", ["val_period", "val_batches"])
@pytest.mark.parametrize("value", [None, "5"], ids=["null", "string"])
def test_refused_config_names_a_period_or_a_cap_that_is_no_integer(tmp_path, key, value):
    """Catches a bare TypeError from comparing the value with 0."""
    with pytest.raises(LiftError, match=rf"sft\.{key}"):
        _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft={key: value})


def test_refused_config_with_a_validation_list_of_no_mappings(tmp_path):
    """Catches a malformed data.validation lifted as an inert knob when nothing
    scores it: NeMo RL loads the validation datasets whatever the triggers."""
    with pytest.raises(LiftError, match=r"data\.validation"):
        _lift(tmp_path, SQUAD, {}, validation=[1, 2], sft={"val_at_start": False})


def test_refused_config_with_an_evaluation_batch_of_no_rows(tmp_path):
    """Catches a batch size of 0 lifted closed when every row is scored: the
    framework cannot build that loader."""
    with pytest.raises(LiftError, match=r"sft\.val_global_batch_size"):
        _lift(tmp_path, SQUAD, {}, validation=SQUAD_VALIDATION, sft={**EVERY_ROW, "val_global_batch_size": 0})
