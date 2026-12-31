"""NeMo RL front-end: an SFT config (examples/configs yaml) -> TrainIR.

It imports nothing from nemo_rl. What each knob means was read from the
framework's source, cited where it is used. The facts the whole table rests on:

- NLLLoss (nemo_rl/algorithms/loss_functions.py:484-561) masks the token
  logprobs by token_mask[:,1:]*sample_mask and divides by the count of valid
  tokens of the whole batch (global_valid_toks). Each micro-batch adds
  sum/global_valid_toks, so the loss does not depend on the micro-batch size
  and micro-batching is an execution knob.
- The SFT step (nemo_rl/algorithms/sft.py) is policy.train(BatchedDataDict{
  input_ids,input_lengths,token_mask,sample_mask}, NLLLoss()).
- The run length is min(max_num_epochs*len(loader), max_num_steps); len(loader)
  is not known from the config, so the horizon is max_num_steps, with a note.
- The DTensor SFT path has no learning-rate scheduler, hence ConstLR.
  megatron_cfg.scheduler applies only when megatron_cfg.enabled.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import replace
from typing import Any

import yaml

from lift import ir
from lift.dataset import with_conversations
from lift.frontends.base import KnobClass, LedgerEntry, LiftResult


class LiftError(Exception):
    pass


# --- ${...} resolution (the subset of OmegaConf the configs use: refs, mul, max)

_INNERMOST_REFERENCE = re.compile(r"\$\{([^${}]+)\}")


def _lookup(root: dict, dotted: str):
    value: Any = root
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            raise LiftError(f"unresolvable interpolation: ${{{dotted}}}")
        value = value[part]
    return value


def _evaluate(root: dict, expression: str):
    """The value of the text inside one ${...}: `mul:a,b`, `max:a,b,...` or a dotted key."""
    for function in ("mul", "max"):
        if expression.startswith(function + ":"):
            operands = []
            for argument in expression[len(function) + 1 :].split(","):
                argument = argument.strip()
                try:
                    operands.append(float(argument) if "." in argument else int(argument))
                except ValueError:
                    operands.append(_lookup(root, argument))
            result = operands[0] * operands[1] if function == "mul" else max(operands)
            return int(result) if all(isinstance(operand, int) for operand in operands) else result
    return _lookup(root, expression)


def resolve(root: dict) -> dict:
    """Substitutes every ${...} in `root`, in place, innermost first, until none
    is left. Returns `root`."""

    def substitute(text: str):
        match = _INNERMOST_REFERENCE.search(text)
        if not match:
            return text, False
        value = _evaluate(root, match.group(1).strip())
        if match.span() == (0, len(text)):
            return value, True  # the whole string is one reference: keep the value's type
        return text[: match.start()] + str(value) + text[match.end() :], True

    def resolve_container(container) -> bool:
        changed = False
        items = container.items() if isinstance(container, dict) else enumerate(container)
        for key, value in list(items):
            if isinstance(value, str):
                container[key], substituted = substitute(value)
                changed |= substituted
            elif isinstance(value, (dict, list)):
                changed |= resolve_container(value)
        return changed

    for _ in range(20):
        if not resolve_container(root):
            return root
    raise LiftError("interpolation did not reach fixpoint (cycle?)")


# --- config loading with `defaults:` includes ----------------------------------


def _deep_merge(base: dict, overlay: dict) -> dict:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str) -> dict:
    """The yaml at `path` over nemo_rl's `defaults:` include chain (one relative
    path string or a list of strings): the bases merged in order, the file's own keys last.
    Invalid defaults shapes raise LiftError; a cycle includes the chain of repeated includes."""
    return _load_config(path, ())


def _load_config(path: str, ancestors: tuple[str, ...]) -> dict:
    # The containing directory determines where a relative include is read.
    # A symlink to a config in another directory can give it different bases.
    identity = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    if identity in ancestors:
        cycle = (*ancestors[ancestors.index(identity):], identity)
        raise LiftError(f"defaults include cycle: {' -> '.join(cycle)}")
    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise LiftError(f"{path}: not a mapping")
    bases = config.pop("defaults", None)
    if bases is None:
        return config
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(base, str) for base in bases):
        raise LiftError(f"{path}: defaults is {bases!r}; expected a file name or a list of file names")
    merged: dict = {}
    chain = (*ancestors, identity)
    for base in bases:
        merged = _deep_merge(merged, _load_config(os.path.join(os.path.dirname(path), base), chain))
    return _deep_merge(merged, config)


def _flatten(config: dict, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}. An empty mapping stays a value."""
    flat: dict[str, Any] = {}
    for name, value in config.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, key + "."))
        else:
            flat[key] = value
    return flat


# --- the knobs of one config ---------------------------------------------------


class _Knobs:
    """The flattened config, read once per key. Every key read is recorded in
    the ledger under the class the caller gives it; the keys nobody read are
    the unknown ones."""

    def __init__(self, source: str, config: dict):
        self.source = source
        self.flat = _flatten(config)
        self.unread = set(self.flat)
        self.ledger: list[LedgerEntry] = []
        self.profile: dict[str, Any] = {}
        self.assets: dict[str, str] = {}
        self._dataset_entries: dict[str, int] = {}  # dataset key -> its index in the ledger

    def loc(self, key: str) -> ir.Loc:
        return ir.Loc(self.source, key)

    def take(self, key: str, default=None, required=False):
        """The key's value, marked read; `default` when the config lacks it."""
        if key in self.unread:
            self.unread.discard(key)
            return self.flat[key]
        if required:
            raise LiftError(f"{self.source}: missing required key {key}")
        return default

    def program(self, key: str, value, note: str = ""):
        self.ledger.append(LedgerEntry(key, KnobClass.PROGRAM, value, note))
        return value

    def execution(self, key: str, value, note: str = "exec"):
        self.ledger.append(LedgerEntry(key, KnobClass.EXECUTION, value, note))
        self.profile[key] = value
        return value

    def transform(self, key: str, value, note: str):
        self.ledger.append(LedgerEntry(key, KnobClass.TRANSFORM, value, note))

    def inexpressible(self, key: str, value, note: str):
        self.ledger.append(LedgerEntry(key, KnobClass.INEXPRESSIBLE, value, note))

    def unknown(self, key: str, value, note: str):
        self.ledger.append(LedgerEntry(key, KnobClass.UNKNOWN, value, note))

    def unknown_subtree(self, key: str, note: str) -> None:
        """One unknown entry for the mapping or the list at `key`; the keys
        beneath it get none of their own."""
        beneath = sorted(unread for unread in self.unread if unread == key or unread.startswith(key + "."))
        self.unread.difference_update(beneath)
        self.unknown(key, self.flat[key] if key in self.flat else {name: self.flat[name] for name in beneath}, note)

    _DATASET_KEY_RANK = {KnobClass.EXECUTION: 0, KnobClass.PROGRAM: 1, KnobClass.UNKNOWN: 2}

    def dataset_key(self, key: str, klass: KnobClass, value, note: str = ""):
        """Records a key of a dataset mapping, marked read, and returns `value`.
        Each dataset that lacks a key reads it from data.default, so one key
        is asked for by several readers: it gets one entry, of the highest
        class a reader gave it (unknown over program over execution). A
        data.default key stays in the profile whatever its class: the native
        emitter writes it back and decides each dataset's keys beside it."""
        self.unread.discard(key)
        entry = LedgerEntry(key, klass, value, note)
        index = self._dataset_entries.get(key)
        if index is None:
            self._dataset_entries[key] = len(self.ledger)
            self.ledger.append(entry)
        elif self._DATASET_KEY_RANK[klass] > self._DATASET_KEY_RANK[self.ledger[index].klass]:
            self.ledger[index] = entry
        if key in self.flat and (klass is KnobClass.EXECUTION or key.startswith("data.default.")):
            self.profile[key] = self.flat[key]
        return value

    def take_execution_subtree(self, prefix: str, note: str = "exec"):
        """Every unread key under `prefix`, as an execution knob."""
        for key in sorted(key for key in self.unread if key.startswith(prefix)):
            self.execution(key, self.take(key), note)


# --- adapter -------------------------------------------------------------------


def _megatron_adapter(knobs: _Knobs) -> ir.Lora | None:
    prefix = "policy.megatron_cfg.peft."
    if not knobs.take(prefix + "enabled"):
        knobs.program(prefix + "enabled", False, "full finetune")
        knobs.take_execution_subtree(prefix, "inert (peft disabled)")
        return None
    knobs.program(prefix + "enabled", True)
    rank = knobs.program(prefix + "dim", knobs.take(prefix + "dim"))
    alpha = knobs.program(prefix + "alpha", knobs.take(prefix + "alpha"))
    targets = tuple(knobs.take(prefix + "target_modules") or [])
    knobs.program(prefix + "target_modules", list(targets))
    excluded = knobs.take(prefix + "exclude_modules") or []
    if excluded:
        knobs.inexpressible(prefix + "exclude_modules", excluded, "no exclude list on surface")
    dropout = knobs.take(prefix + "dropout") or 0.0
    if dropout:
        knobs.inexpressible(prefix + "dropout", dropout, "tinker LoRA has no dropout")
    knobs.take_execution_subtree(prefix, "peft impl details")
    return ir.Lora(rank=int(rank), alpha=float(alpha), targets=targets)


def _dtensor_adapter(knobs: _Knobs) -> ir.Lora | None:
    prefix = "policy.dtensor_cfg.lora_cfg."
    if not knobs.take(prefix + "enabled"):
        knobs.program(prefix + "enabled", False, "full finetune")
        knobs.take_execution_subtree(prefix, "inert (lora disabled)")
        return None
    knobs.program(prefix + "enabled", True)
    rank = knobs.program(prefix + "dim", knobs.take(prefix + "dim"))
    alpha = knobs.program(prefix + "alpha", knobs.take(prefix + "alpha"))
    match_all = knobs.take(prefix + "match_all_linear")
    targets = tuple(knobs.take(prefix + "target_modules") or [])
    knobs.program(prefix + "match_all_linear", match_all)
    knobs.program(prefix + "target_modules", list(targets))
    if match_all:
        targets = ()
    excluded = knobs.take(prefix + "exclude_modules") or []
    if excluded:
        knobs.inexpressible(prefix + "exclude_modules", excluded, "no exclude list on surface")
    else:
        knobs.program(prefix + "exclude_modules", excluded)
    dropout = knobs.take(prefix + "dropout") or 0.0
    if dropout:
        knobs.inexpressible(prefix + "dropout", dropout, "tinker LoRA has no dropout")
    else:
        knobs.program(prefix + "dropout", 0.0)
    knobs.execution(
        prefix + "dropout_position",
        knobs.take(prefix + "dropout_position"),
        "inert (dropout=0)" if not dropout else "exec",
    )
    knobs.transform(
        prefix + "lora_A_init",
        knobs.take(prefix + "lora_A_init"),
        "init handled by target runtime; endpoint-level effect, certifier grades",
    )
    knobs.execution(prefix + "use_triton", knobs.take(prefix + "use_triton"), "kernel choice")
    return ir.Lora(rank=int(rank), alpha=float(alpha), targets=targets)


def _adapter(knobs: _Knobs, megatron_on: bool) -> ir.Lora | None:
    if megatron_on:
        adapter = _megatron_adapter(knobs)
        knobs.take_execution_subtree("policy.dtensor_cfg.lora_cfg.", "inert (megatron path)")
        return adapter
    return _dtensor_adapter(knobs)


# --- datasets ------------------------------------------------------------------

# What the front-end knows of NeMo RL's dataset classes; the native emitter reads the same names.
# A data_path with one of these suffixes is read as one local file (FILEEXT2TYPE,
# nemo_rl/data/datasets/utils.py); any other is a Hugging Face path.
DATA_FILE_SUFFIXES = (".arrow", ".csv", ".json", ".jsonl", ".parquet", ".txt")
SQUAD_HUB_PATH = "rajpurkar/squad"  # response_datasets/squad.py
# SquadDataset.format_data: system = context, user = question, assistant = answers.text[0]
SQUAD_MAPPING = "nemo_rl.squad"
OPENMATHINSTRUCT2_HUB_PATH = "nvidia/OpenMathInstruct-2"  # response_datasets/openmathinstruct2.py
OPENMATHINSTRUCT2_INPUT_FIELD = "problem"
OPENMATHINSTRUCT2_SPLITS = ("train", "train_1M", "train_2M", "train_5M")
DEFAULT_HOLDOUT_SEED = 42  # the seed default of both classes that hold rows out
# OpenAIFormatDataset reads its data_path with the json loader whatever the suffix
# (response_datasets/oai_format_dataset.py:143); the term holds such a file only under these two
OPENAI_FORMAT_FILE_SUFFIXES = (".json", ".jsonl")
OPENAI_FORMAT_TOOL_KEY = "tools"  # the class's default tool_key; a null is no tools column
# The processor whose rules Render and Truncate hold: the loss on the assistant turns, an
# over-length sample stubbed and out of the loss (nemo_rl/data/processors.py:140-187)
SFT_PROCESSOR = "sft_processor"
# The profile key the native emitter divides a cap on the evaluation rows by
VAL_BATCH_SIZE_KEY = "sft.val_global_batch_size"
# Every key some dataset class of the table reads. Each class takes the others in **kwargs and drops them.
_CLASS_KEYS = (
    "data_path",
    "subset",
    "split",
    "input_key",
    "output_key",
    "split_validation_size",
    "seed",
    "chat_key",
    "system_key",
    "system_prompt",
    "tool_key",
    "use_preserving_dataset",
)


def is_data_file(data_path: str) -> bool:
    return os.path.splitext(data_path)[-1] in DATA_FILE_SUFFIXES


class _DatasetKeys:
    """One dataset mapping, data.train or data.validation, as its class
    receives it: NeMo RL gives the mapping each key it lacks from data.default
    before it builds the dataset (update_single_dataset_config,
    nemo_rl/data/datasets/utils.py, called per dataset in examples/run_sft.py)."""

    def __init__(self, knobs: _Knobs, prefix: str):
        self.knobs = knobs
        self.prefix = prefix
        self.asked: set[str] = set()  # the names some reader asked for

    @property
    def loc(self) -> ir.Loc:
        return self.knobs.loc(self.prefix)

    def own(self, name: str) -> str:
        return f"{self.prefix}.{name}"

    def key(self, name: str) -> str | None:
        """The config key that decides `name` for this dataset; None when the
        config does not set it."""
        self.asked.add(name)
        own, default = self.own(name), f"data.default.{name}"
        flat = self.knobs.flat
        if own in flat:
            if default in flat:
                self.knobs.dataset_key(default, KnobClass.EXECUTION, flat[default], "inert where a dataset sets the key")
            return own
        return default if default in flat else None

    def program(self, key: str, value, note: str = ""):
        return self.knobs.dataset_key(key, KnobClass.PROGRAM, value, note)

    def unknown(self, key: str, value, note: str) -> None:
        self.knobs.dataset_key(key, KnobClass.UNKNOWN, value, note)

    def value(self, name: str, default, note: str, kind: type | tuple[type, ...] = object):
        """The value of a key the class reads: the config's, recorded as a
        program knob, or the class's `default` when the config lacks the key.
        NeMo RL fills a default only for an absent key and hands an explicit
        null to the class, so a null is refused here, as is a value that is
        not of `kind`."""
        key = self.key(name)
        if key is None:
            return default
        value = self.knobs.flat[key]
        if value is None:
            raise LiftError(f"{self.knobs.source}: {key} is null; NeMo RL passes the null to the dataset class")
        if isinstance(value, bool) or not isinstance(value, kind):
            raise LiftError(f"{self.knobs.source}: {key} is {value!r}, of type {type(value).__name__}")
        return self.program(key, value, note)

    def nullable(self, name: str) -> tuple[str | None, str | None]:
        """The deciding key of a key whose null the class takes as unset, and
        its value: a string or None."""
        key = self.key(name)
        if key is None:
            return None, None
        value = self.knobs.flat[key]
        if value is not None and not isinstance(value, str):
            raise LiftError(f"{self.knobs.source}: {key} is {value!r}, of type {type(value).__name__}")
        return key, value

    def inert(self, names: tuple[str, ...], reader: str) -> None:
        """Keys the class accepts and does not read."""
        for name in names:
            key = self.key(name)
            if key:
                self.knobs.dataset_key(
                    key, KnobClass.EXECUTION, self.knobs.flat[key], f"inert ({reader} does not read it)"
                )


def _split(keys: _DatasetKeys, default: str, null_is_default: bool) -> tuple[str, str]:
    """The key that decides the split and the split, recorded once as a program
    knob, whether or not the config sets it."""
    flat = keys.knobs.flat
    key = keys.key("split") or keys.own("split")
    value = flat[key] if key in flat else None
    if null_is_default:
        # load_dataset_from_path tests the split for truth: "" is no split either
        value = value or default
    elif value is None:
        if key in flat:
            raise LiftError(f"{keys.knobs.source}: {key} is null; the dataset class indexes the splits with it")
        value = default
    return key, keys.program(key, value)


def _less_held_out(
    keys: _DatasetKeys, source: ir.HubSource | ir.FileSource, default_size: float
) -> ir.DatasetExpr:
    """`source` less the rows the class holds out for validation
    (RawDataset.split_train_validation: train_test_split(test_size, seed), only
    when the size is above 0; a size of 1 or more is a row count)."""
    size = keys.value("split_validation_size", default_size, "rows held out of the dataset", kind=(int, float))
    if not size > 0:  # as upstream tests it: a NaN is no split either
        keys.inert(("seed",), "no rows are held out, so the class")
        return source
    seed = keys.value("seed", DEFAULT_HOLDOUT_SEED, "seed of the held-out split", kind=int)
    return ir.Holdout(int(size) if size >= 1 else float(size), seed, ir.HoldoutPart.TRAIN, source)


def _squad(keys: _DatasetKeys) -> ir.DatasetExpr:
    _, split = _split(keys, "train", null_is_default=False)
    source = ir.HubSource(SQUAD_HUB_PATH, None, split, loc=keys.loc)
    return ir.Conversations(ir.NamedMapping(SQUAD_MAPPING), source)


def _openmathinstruct2(keys: _DatasetKeys) -> ir.DatasetExpr:
    split_key, split = _split(keys, "train_1M", null_is_default=False)
    if split not in OPENMATHINSTRUCT2_SPLITS:
        raise LiftError(
            f"{keys.knobs.source}: {split_key} is {split!r}; "
            f"OpenMathInstruct-2 has {', '.join(OPENMATHINSTRUCT2_SPLITS)}"
        )
    output_field = keys.value("output_key", "expected_answer", "the assistant turn's field", kind=str)
    source = ir.HubSource(OPENMATHINSTRUCT2_HUB_PATH, None, split, loc=keys.loc)
    mapping = ir.PromptResponse(OPENMATHINSTRUCT2_INPUT_FIELD, output_field, messages_column_wins=False)
    return ir.Conversations(mapping, _less_held_out(keys, source, default_size=0.05))


def _response_dataset(keys: _DatasetKeys) -> ir.DatasetExpr:
    source_name = keys.knobs.source
    data_path = keys.value("data_path", None, "the file or Hugging Face dataset the class reads", kind=str)
    if data_path is None:
        raise LiftError(f"{source_name}: dataset_name ResponseDataset needs {keys.own('data_path')}")
    subset_key = keys.key("subset")
    subset = keys.program(subset_key, keys.knobs.flat[subset_key], "Hugging Face config name") if subset_key else None
    split_key, split = _split(keys, "train", null_is_default=True)
    source: ir.HubSource | ir.FileSource
    if is_data_file(data_path):
        if subset is not None:  # load_dataset_from_path asserts it, "" included
            raise LiftError(f"{source_name}: {subset_key} is set for the data file {data_path}; NeMo RL refuses it")
        if split != "train":
            raise LiftError(
                f"{source_name}: {split_key} is {split!r} for the data file {data_path}; a file has only train"
            )
        source = ir.FileSource(data_path, loc=keys.loc)
    else:
        # for a Hugging Face path the loader tests the subset for truth: "" is no config name
        source = ir.HubSource(data_path, subset or None, split, loc=keys.loc)
    mapping = ir.PromptResponse(
        keys.value("input_key", "input", "the user turn's field", kind=str),
        keys.value("output_key", "output", "the assistant turn's field", kind=str),
        messages_column_wins=True,  # ResponseDataset.__init__ maps only rows without a messages column
    )
    return ir.Conversations(mapping, _less_held_out(keys, source, default_size=0))


def _openai_format(keys: _DatasetKeys) -> ir.DatasetExpr:
    """OpenAIFormatDataset (response_datasets/oai_format_dataset.py:122-200):
    the conversation is row[chat_key], and a row that has tool_key carries its
    tools to the chat template. The class holds no rows out. With system_key
    or system_prompt it puts a system message before each conversation, which
    the term has no node for: a hole."""
    knobs = keys.knobs
    data_path = keys.value("data_path", None, "the JSON file the class reads", kind=str)
    if data_path is None:
        raise LiftError(f"{knobs.source}: dataset_name openai_format needs {keys.own('data_path')}")
    column = keys.value("chat_key", "messages", "the column that holds the conversation", kind=str)
    tools_key, tools_column = keys.nullable("tool_key")
    if tools_key is None:
        tools_column = OPENAI_FORMAT_TOOL_KEY
    else:
        # format_data tests the key for truth: "" is no tools column either
        tools_column = keys.program(tools_key, tools_column or None, "the column that holds the tool definitions")
    # The flag picks one of two loaders (oai_format_dataset.py:141-180). Measured with datasets
    # 4.8.5 on three files, with and without tools: both give the file's rows and the same token ids.
    flag_key = keys.key("use_preserving_dataset") or keys.own("use_preserving_dataset")
    flag = knobs.flat[flag_key] if flag_key in knobs.flat else False
    knobs.dataset_key(flag_key, KnobClass.EXECUTION, flag, "which loader reads the file; the rows are the same")
    hole: ir.Hole | None = None
    for name in ("system_prompt", "system_key"):
        key, value = keys.nullable(name)
        if name == "system_prompt":
            value = value or None  # format_data tests it for truth; it tests system_key against None
        if value is not None:
            keys.unknown(key, value, "a system message put before each conversation")
            hole = ir.Hole(ir.HoleKind.UNKNOWN, ty="conversations with a system message", loc=knobs.loc(key))
        elif key:
            keys.program(key, None, "unset")
    if hole is not None:
        return hole
    if not data_path.endswith(OPENAI_FORMAT_FILE_SUFFIXES):
        key = keys.key("data_path")
        keys.unknown(key, data_path, "read as JSON whatever its suffix says")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty=f"rows of {data_path} read as JSON", loc=knobs.loc(key))
    return ir.Conversations(ir.MessagesColumn(column, tools_column), ir.FileSource(data_path, loc=keys.loc))


# dataset_name -> the conversations its class yields. NeMo RL's registry (DATASET_REGISTRY,
# nemo_rl/data/datasets/response_datasets) holds more names; one not listed here is an unknown knob.
_DATASET_CLASSES = {
    "squad": _squad,
    "OpenMathInstruct-2": _openmathinstruct2,
    "ResponseDataset": _response_dataset,
    "openai_format": _openai_format,
}


def _processor(keys: _DatasetKeys) -> None:
    """Checks that the dataset's processor is the one the term's Render and
    Truncate describe. NeMo RL reads the name per dataset: the mapping's
    processor key, filled from data.default, else the registry name `default`
    (RawDataset.set_processor, nemo_rl/data/datasets/raw_dataset.py:51-60),
    which is math_hf_data_processor (nemo_rl/data/processors.py:794). Any
    other processor than sft_processor is an unknown knob."""
    key = keys.key("processor")
    if key is None:
        keys.unknown(keys.own("processor"), "default", "absent: NeMo RL runs its `default` processor")
        return
    name = keys.knobs.flat[key]
    if name == SFT_PROCESSOR:
        keys.program(key, name)
    else:
        keys.unknown(key, name, "processor not in the front-end's table")


def _dataset_conversations(keys: _DatasetKeys) -> ir.DatasetExpr:
    """The conversations of one dataset mapping, or a hole for a class the
    table above does not hold."""
    _processor(keys)
    name_key = keys.key("dataset_name")
    dataset_name = keys.knobs.flat[name_key] if name_key else None
    if dataset_name is None:
        raise LiftError(
            f"{keys.knobs.source}: no dataset name in {keys.own('dataset_name')} or data.default.dataset_name"
        )
    if dataset_name not in _DATASET_CLASSES:
        keys.unknown(name_key, dataset_name, "dataset class not in the front-end's table")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty=f"conversations of {dataset_name}", loc=keys.knobs.loc(name_key))
    keys.program(name_key, dataset_name)
    conversations = _DATASET_CLASSES[dataset_name](keys)
    keys.inert(tuple(name for name in _CLASS_KEYS if name not in keys.asked), dataset_name)
    return conversations


def _train_conversations(knobs: _Knobs) -> ir.DatasetExpr:
    if isinstance(knobs.flat.get("data.train"), list):
        # NeMo RL concatenates the list's datasets (merge_datasets); the term has no node for that
        knobs.unknown_subtree("data.train", "several datasets, concatenated")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty="conversations of several datasets", loc=knobs.loc("data.train"))
    return _dataset_conversations(_DatasetKeys(knobs, "data.train"))


def chat_template_reading(template: str) -> str:
    """What NeMo RL v0.8.0's get_tokenizer does with a string chat_template:
    "default" keeps the model's template, "file" opens the path, "inline" is the text."""
    if template.lower() == "default":
        return "default"
    if template.endswith(".jinja"):
        return "file"
    return "inline"


def _renderer(knobs: _Knobs) -> str:
    """The renderer's name. A chat template is named by a digest of its text;
    the text itself goes to the assets. NeMo RL v0.8.0's get_tokenizer
    (nemo_rl/algorithms/utils.py) opens .jinja paths from the launch directory,
    keeps the model's template for 'default', and uses passthrough for null."""
    key = "policy.tokenizer.chat_template"
    template = knobs.take(key, default="default")
    if template is None:
        # nemo_rl/data/chat_templates.py: COMMON_CHAT_TEMPLATES.passthrough_prompt_response
        template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    if not isinstance(template, str):
        raise LiftError(f"{knobs.source}: {key} must be a string or null, got {template!r}")
    reading = chat_template_reading(template)
    if reading == "default":
        renderer = "model_default"
    else:
        if reading == "file":
            try:
                with open(template) as file:
                    template = file.read()
            except (OSError, UnicodeDecodeError) as error:
                raise LiftError(f"{knobs.source}: cannot read {key} {template!r}: {error}") from error
        renderer = "jinja:" + hashlib.sha256(template.encode()).hexdigest()[:8]
        knobs.assets[renderer] = template
    knobs.program(key, renderer, "renderer identity = template digest")
    template_kwargs = knobs.take("policy.tokenizer.chat_template_kwargs")
    if template_kwargs:
        knobs.transform(
            "policy.tokenizer.chat_template_kwargs", template_kwargs, "template kwargs -> renderer cfg"
        )
    else:
        knobs.program("policy.tokenizer.chat_template_kwargs", None)
    return renderer


def _tokenize_and_truncate(knobs: _Knobs, model: str, rendered: ir.Render) -> ir.Truncate:
    tokenizer = knobs.program("policy.tokenizer.name", knobs.take("policy.tokenizer.name", default=model))
    add_bos = knobs.program("data.add_bos", knobs.take("data.add_bos", default=True))
    add_eos = knobs.program("data.add_eos", knobs.take("data.add_eos", default=True))
    knobs.program("data.add_generation_prompt", knobs.take("data.add_generation_prompt", default=False))
    # The engine's sequence capacity bounds allocation, not the data: an execution
    # knob. The program's bound is data.max_input_seq_length, which defaults to it.
    capacity = knobs.execution(
        "policy.max_total_sequence_length",
        knobs.take("policy.max_total_sequence_length"),
        "engine sequence capacity",
    )
    max_length = knobs.program(
        "data.max_input_seq_length",
        knobs.take("data.max_input_seq_length", default=capacity),
        "defaults to policy.max_total_sequence_length",
    )
    if max_length is None:
        raise LiftError(f"{knobs.source}: no sequence-length bound found")
    tokenized = ir.Tokenize(str(tokenizer), rendered, add_bos=bool(add_bos), add_eos=bool(add_eos))
    # sft_processor stubs an over-length sample and sets its loss_multiplier to 0
    # (processors.py:171-177); it does not truncate.
    return ir.Truncate(int(max_length), tokenized, policy=ir.OverlengthPolicy.MASK_OUT)


def _prompt_files(knobs: _Knobs) -> None:
    for key in ("data.default.prompt_file", "data.default.system_prompt_file"):
        value = knobs.take(key)
        if value:
            knobs.transform(key, value, "prompt injection -> renderer cfg")
        else:
            knobs.program(key, None)


def _train_dataset(knobs: _Knobs, model: str, conversations: ir.DatasetExpr) -> ir.Batches:
    # roles_to_train_on defaults to ["assistant"] (llm_message_utils.py:150)
    rendered = ir.Render(_renderer(knobs), conversations, train_on="assistant")
    truncated = _tokenize_and_truncate(knobs, model, rendered)
    batch_size = knobs.program(
        "policy.train_global_batch_size", knobs.take("policy.train_global_batch_size", required=True)
    )
    epochs = knobs.program("sft.max_num_epochs", knobs.take("sft.max_num_epochs", default=1))
    shuffle = knobs.program("data.shuffle", knobs.take("data.shuffle", default=True))
    seed = knobs.take("sft.seed", default=42)
    knobs.program("sft.seed", seed)
    knobs.execution("data.num_workers", knobs.take("data.num_workers"), "loader parallelism")
    _prompt_files(knobs)
    return ir.Batches(int(batch_size), int(epochs), int(seed) if shuffle else None, truncated)


# --- evaluation ----------------------------------------------------------------


def _sft_value(knobs: _Knobs, key: str, default):
    """The sft key's value, marked read: the config's, which must be of the
    type of `default`, or `default`, SFTConfig's own (nemo_rl/algorithms/
    sft.py:65-77), when the config lacks the key."""
    if key not in knobs.flat:
        return default
    value = knobs.take(key)
    if type(value) is not type(default):
        raise LiftError(f"{knobs.source}: {key} is {value!r}, not of type {type(default).__name__}")
    return value


def _validation_count(knobs: _Knobs) -> int:
    """The number of data.validation datasets (examples/run_sft.py:120-126):
    none for a null or an absent key, one for a mapping, a list's length."""
    validation = knobs.flat.get("data.validation")  # a mapping that has keys is flattened away
    if isinstance(validation, list):
        if not all(isinstance(entry, dict) for entry in validation):
            raise LiftError(f"{knobs.source}: data.validation is {validation!r}; NeMo RL needs mappings")
        return len(validation)
    if validation == {} or any(key.startswith("data.validation.") for key in knobs.flat):
        return 1
    if validation is not None:
        raise LiftError(f"{knobs.source}: data.validation is {validation!r}; NeMo RL needs a mapping or a list")
    return 0


def _eval_conversations(
    knobs: _Knobs, train_conversations: ir.DatasetExpr, count: int, period: int
) -> ir.DatasetExpr | None:
    """The conversations NeMo RL scores: the rows the training dataset holds
    out, then every data.validation dataset, concatenated (examples/
    run_sft.py:107-143). One set is a closed term; the concatenation of
    several has no node, and neither has the set of an unknown training
    class, which may hold rows out: a hole."""
    if count == 0 and "data.validation" in knobs.flat:
        knobs.program("data.validation", knobs.take("data.validation"), "no evaluation dataset of its own")
    if isinstance(train_conversations, ir.Hole):
        if count:
            knobs.unknown_subtree("data.validation", "joined to the rows an unknown training class holds out")
        loc = knobs.loc("data.train")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty="evaluation conversations of an unknown training class", loc=loc)
    assert isinstance(train_conversations, ir.Conversations)
    held_out = train_conversations.inner if isinstance(train_conversations.inner, ir.Holdout) else None
    if count + (held_out is not None) > 1:
        knobs.unknown_subtree("data.validation", "several evaluation sets, concatenated")
        loc = knobs.loc("data.validation")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty="conversations of several evaluation sets", loc=loc)
    if count == 1:
        knobs.take("data.validation")  # set only for an empty mapping: a dataset of the defaults alone
        # the rows left after the class's own split, when it makes one (run_sft.py:128-129)
        return _dataset_conversations(_DatasetKeys(knobs, "data.validation"))
    if held_out is not None:
        return replace(train_conversations, inner=replace(held_out, part=ir.HoldoutPart.HELD_OUT))
    if period > 0:
        raise LiftError(
            f"{knobs.source}: sft.val_period is {period} and the config has no evaluation set; "
            "NeMo RL asserts when it validates without one (set sft.val_period: 0)"
        )
    return None


def _evaluation(
    knobs: _Knobs, train_dataset: ir.Batches, train_conversations: ir.DatasetExpr
) -> tuple[ir.DatasetExpr | None, ir.Checkpoints]:
    """The evaluation dataset, and the Checkpoints that say when the run scores it.

    NeMo RL scores after every val_period-th step, before the first step with
    val_at_start and after the last with val_at_end (nemo_rl/algorithms/
    sft.py:406, :482). It scores the first val_batches batches of
    val_global_batch_size rows, unshuffled, or every row when val_batches is
    0 or less (:170, :340), and reports a mean over the tokens of those rows
    (:337): the rows are part of the program, the batch size alone is not. A
    set that nothing scores is no evaluation dataset.
    """
    period = _sft_value(knobs, "sft.val_period", 10)
    at_start = _sft_value(knobs, "sft.val_at_start", True)
    at_end = _sft_value(knobs, "sft.val_at_end", False)
    batches = _sft_value(knobs, "sft.val_batches", 8)
    batch_size = _sft_value(knobs, VAL_BATCH_SIZE_KEY, 32)
    knobs.execution("sft.val_micro_batch_size", knobs.take("sft.val_micro_batch_size"))
    conversations = None
    count = _validation_count(knobs)  # NeMo RL loads the validation datasets whether or not it scores them
    if period > 0 or at_start or at_end:
        conversations = _eval_conversations(knobs, train_conversations, count, period)
    else:
        if "data.validation" in knobs.unread:
            knobs.execution("data.validation", knobs.take("data.validation"), "inert (nothing scores it)")
        knobs.take_execution_subtree("data.validation.", "inert (nothing scores it)")
    if conversations is None:
        for name, value in (("val_period", period), ("val_at_start", at_start), ("val_at_end", at_end)):
            knobs.execution(f"sft.{name}", value, "inert (the run scores no evaluation set)")
        knobs.execution("sft.val_batches", batches, "inert (the run scores no evaluation set)")
        knobs.execution(VAL_BATCH_SIZE_KEY, batch_size, "inert (the run scores no evaluation set)")
        return None, ir.Checkpoints()
    if batch_size <= 0:
        raise LiftError(f"{knobs.source}: {VAL_BATCH_SIZE_KEY} is {batch_size}; a batch needs a row")
    knobs.program("sft.val_period", period, "0 or less: at no step")
    knobs.program("sft.val_at_start", at_start)
    knobs.program("sft.val_at_end", at_end)
    knobs.program("sft.val_batches", batches, "0 or less: every row")
    capped = batches > 0 and isinstance(conversations, ir.Conversations)
    if capped:
        take = ir.Take(batches * batch_size, conversations.inner, loc=knobs.loc("sft.val_batches"))
        conversations = replace(conversations, inner=take)
        knobs.program(VAL_BATCH_SIZE_KEY, batch_size, "with sft.val_batches, the rows scored")
        knobs.profile[VAL_BATCH_SIZE_KEY] = batch_size
    else:
        knobs.execution(VAL_BATCH_SIZE_KEY, batch_size, "batch size of the evaluation")
    checkpoints = ir.Checkpoints(eval_every=period if period > 0 else None, eval_at_start=at_start, eval_at_end=at_end)
    if isinstance(conversations, ir.Hole):
        return conversations, checkpoints
    return with_conversations(train_dataset, conversations), checkpoints


# --- loss ----------------------------------------------------------------------


def _loss(knobs: _Knobs) -> ir.Reduce:
    """NLLLoss: the mean over all tokens of the batch (loss_functions.py:550-554)."""
    loc = knobs.loc("nemo_rl.NLLLoss")
    return ir.Reduce(
        ir.Agg.MEAN,
        ir.Count(ir.Tokens()),
        ir.Tokens(),
        ir.PerTokenLoss("ce", loc=loc),
        ir.DataWeight(),
        loc=loc,
    )


# --- optimizer and schedule ----------------------------------------------------


def _megatron_schedule(knobs: _Knobs, learning_rate) -> ir.Sched:
    prefix = "policy.megatron_cfg.scheduler."
    decay_style = knobs.take(prefix + "lr_decay_style", default="constant")
    warmup_steps = knobs.take(prefix + "lr_warmup_iters", default=0) or 0
    warmup_start = knobs.take(prefix + "lr_warmup_init", default=0.0) or 0.0
    constant = ir.ConstLR(float(learning_rate))
    if decay_style != "constant":
        knobs.unknown(prefix + "lr_decay_style", decay_style, "decay style not in table")
        schedule: ir.Sched = constant
    else:
        knobs.program(prefix + "lr_decay_style", decay_style)
        if warmup_steps:
            schedule = ir.WarmupLR(int(warmup_steps), constant, init_frac=float(warmup_start) / float(learning_rate))
            knobs.program(prefix + "lr_warmup_iters", warmup_steps)
            knobs.program(prefix + "lr_warmup_init", warmup_start, "warmup start (init_frac)")
        else:
            schedule = constant
            knobs.program(prefix + "lr_warmup_iters", 0)
            knobs.take(prefix + "lr_warmup_init")
    decay_start, decay_end = knobs.take(prefix + "start_weight_decay"), knobs.take(prefix + "end_weight_decay")
    if decay_start is not None and decay_start != decay_end:
        knobs.unknown(prefix + "start_weight_decay", (decay_start, decay_end), "wd schedule not in table")
    return schedule


def _megatron_optimizer(knobs: _Knobs) -> tuple[ir.AdamW, ir.Sched]:
    knobs.take("policy.optimizer")  # the megatron variants set it to null
    knobs.program("policy.optimizer", None, "disabled; megatron_cfg.optimizer governs")
    knobs.take_execution_subtree("policy.optimizer.", "inert (megatron optimizer governs)")
    prefix = "policy.megatron_cfg.optimizer."
    name = knobs.take(prefix + "optimizer", required=True)
    weight_decay = knobs.program(prefix + "weight_decay", knobs.take(prefix + "weight_decay", default=0.0))
    if name != "adam":
        knobs.inexpressible(prefix + "optimizer", name, "only AdamW on the tinker surface")
    else:
        knobs.program(prefix + "optimizer", name, "adam + weight_decay = AdamW (megatron docs)")
    learning_rate = knobs.program(prefix + "lr", knobs.take(prefix + "lr", required=True))
    beta1 = knobs.program(prefix + "adam_beta1", knobs.take(prefix + "adam_beta1", default=0.9))
    beta2 = knobs.program(prefix + "adam_beta2", knobs.take(prefix + "adam_beta2", default=0.95))
    eps = knobs.program(prefix + "adam_eps", knobs.take(prefix + "adam_eps", default=1e-8))
    grad_clip_norm = knobs.take(prefix + "clip_grad")
    if grad_clip_norm == 0.0:
        grad_clip_norm = None  # megatron's convention: clip_grad 0.0 disables clipping
        knobs.program(prefix + "clip_grad", 0.0, "0.0 = disabled (megatron convention) -> None")
    else:
        knobs.program(prefix + "clip_grad", grad_clip_norm)
    knobs.take("policy.max_grad_norm")
    knobs.program("policy.max_grad_norm", grad_clip_norm, "interpolated into clip_grad")
    optimizer = ir.AdamW(
        beta1=float(beta1),
        beta2=float(beta2),
        eps=float(eps),
        weight_decay=float(weight_decay),
        grad_clip_norm=float(grad_clip_norm) if grad_clip_norm is not None else None,
    )
    schedule = _megatron_schedule(knobs, learning_rate)
    knobs.take_execution_subtree(prefix, "precision/distribution of the optimizer")
    knobs.take_execution_subtree("policy.megatron_cfg.scheduler.", "inert (constant decay)")
    return optimizer, schedule


def _dtensor_optimizer(knobs: _Knobs) -> tuple[ir.AdamW, ir.Sched]:
    name = knobs.take("policy.optimizer.name", required=True)
    if name != "torch.optim.AdamW":
        knobs.inexpressible("policy.optimizer.name", name, "only AdamW on the tinker surface")
    else:
        knobs.program("policy.optimizer.name", name)
    prefix = "policy.optimizer.kwargs."
    learning_rate = knobs.program(prefix + "lr", knobs.take(prefix + "lr", required=True))
    weight_decay = knobs.program(prefix + "weight_decay", knobs.take(prefix + "weight_decay", default=0.0))
    betas = knobs.program(prefix + "betas", knobs.take(prefix + "betas", default=[0.9, 0.95]))
    eps = knobs.program(prefix + "eps", knobs.take(prefix + "eps", default=1e-8))
    for kernel_flag in ("foreach", "fused"):
        knobs.execution(prefix + kernel_flag, knobs.take(prefix + kernel_flag), "kernel choice")
    grad_clip_norm = knobs.program("policy.max_grad_norm", knobs.take("policy.max_grad_norm"))
    optimizer = ir.AdamW(
        beta1=float(betas[0]),
        beta2=float(betas[1]),
        eps=float(eps),
        weight_decay=float(weight_decay),
        grad_clip_norm=float(grad_clip_norm) if grad_clip_norm is not None else None,
    )
    return optimizer, ir.ConstLR(float(learning_rate))  # the DTensor SFT path has no scheduler


# --- horizon, checkpoints, execution -------------------------------------------


def _horizon_and_checkpoints(knobs: _Knobs, evaluated: ir.Checkpoints) -> tuple[int | None, ir.Checkpoints]:
    """The horizon, and `evaluated` with the steps at which the run saves."""
    horizon = knobs.program(
        "sft.max_num_steps",
        knobs.take("sft.max_num_steps"),
        "min(epochs*len(loader), max_num_steps); len(loader) not static",
    )
    save_every = None
    if knobs.take("checkpointing.enabled"):
        knobs.program("checkpointing.enabled", True)
        save_every = knobs.program("checkpointing.save_period", knobs.take("checkpointing.save_period"))
    else:
        knobs.program("checkpointing.enabled", False)
        knobs.take("checkpointing.save_period")
    knobs.take_execution_subtree("checkpointing.", "observability")
    checkpoints = replace(evaluated, save_every=int(save_every) if save_every else None, publish=ir.Publish.NONE)
    return (int(horizon) if horizon is not None else None), checkpoints


def _execution_knobs(knobs: _Knobs, megatron_on: bool) -> None:
    knobs.execution(
        "policy.train_micro_batch_size",
        knobs.take("policy.train_micro_batch_size"),
        "grad-accum granularity; loss is grouping-invariant (global_valid_toks)",
    )
    knobs.execution("policy.precision", knobs.take("policy.precision"), "numerics; certifier grades")
    knobs.execution(
        "policy.offload_optimizer_for_logprob", knobs.take("policy.offload_optimizer_for_logprob")
    )
    knobs.take_execution_subtree("policy.dtensor_cfg.", "parallelism/memory")
    knobs.take_execution_subtree("policy.dynamic_batching.", "micro-batch shaping")
    knobs.take_execution_subtree("policy.sequence_packing.", "micro-batch shaping")
    knobs.execution(
        "policy.make_sequence_length_divisible_by",
        knobs.take("policy.make_sequence_length_divisible_by"),
        "padding rule",
    )
    knobs.take_execution_subtree(
        "policy.megatron_cfg.", "engine block" if megatron_on else "inert (megatron disabled)"
    )
    knobs.take_execution_subtree("cluster.", "topology")
    knobs.take_execution_subtree("logger.", "observability")


# --- the front-end -------------------------------------------------------------


def _one_validation_mapping(path: str, config: dict) -> dict:
    """`config`, with a data.validation list of one mapping replaced by that
    mapping: NeMo RL makes the list from the mapping (examples/run_sft.py:122-123)."""
    data = config.get("data")
    if not isinstance(data, dict):
        raise LiftError(f"{path}: not an SFT config (no top-level 'data' mapping)")
    validation = data.get("validation")
    if isinstance(validation, list) and len(validation) == 1 and isinstance(validation[0], dict):
        return {**config, "data": {**data, "validation": validation[0]}}
    return config


def elaborate_sft(path: str) -> LiftResult:
    """Lifts the SFT config at `path`. The ledger lists the knobs in the order
    they are read here, and ends with the ones nothing read, as unknown.
    Run from NeMo RL's launch directory: relative chat-template paths are
    read from the current working directory, not from the config directory."""
    config = resolve(load_config(path))
    if "sft" not in config:
        raise LiftError(f"{path}: not an SFT config (no top-level 'sft')")
    knobs = _Knobs(path, _one_validation_mapping(path, config))

    model = knobs.program("policy.model_name", knobs.take("policy.model_name", required=True))
    megatron_on = bool(knobs.take("policy.megatron_cfg.enabled"))
    knobs.program(
        "policy.megatron_cfg.enabled",
        megatron_on,
        "megatron execution path" if megatron_on else "inert engine block",
    )
    adapter = _adapter(knobs, megatron_on)
    train_conversations = _train_conversations(knobs)
    train_dataset = _train_dataset(knobs, model, train_conversations)
    eval_dataset, evaluated = _evaluation(knobs, train_dataset, train_conversations)
    loss = _loss(knobs)
    optimizer, schedule = _megatron_optimizer(knobs) if megatron_on else _dtensor_optimizer(knobs)
    horizon, checkpoints = _horizon_and_checkpoints(knobs, evaluated)
    _execution_knobs(knobs, megatron_on)
    for key in sorted(knobs.unread):
        knobs.unknown(key, knobs.flat[key], "unmapped")

    program = ir.Program(
        model_ref=str(model),
        adapter=adapter,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
        opt=optimizer,
        lr=schedule,
        horizon=horizon,
        checkpoints=checkpoints,
        loc=ir.Loc(path, ""),
    )
    return LiftResult(source=path, program=program, profile=knobs.profile, ledger=knobs.ledger, assets=knobs.assets)
