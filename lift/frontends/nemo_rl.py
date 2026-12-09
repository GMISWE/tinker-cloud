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
from typing import Any

import yaml

from lift import ir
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
    path or a list): the bases merged in order, the file's own keys last."""
    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise LiftError(f"{path}: not a mapping")
    bases = config.pop("defaults", None)
    if bases is None:
        return config
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = _deep_merge(merged, load_config(os.path.join(os.path.dirname(path), base)))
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


# --- stream --------------------------------------------------------------------


def _train_dataset_key(knobs: _Knobs, name: str) -> str | None:
    """The config key that decides `name` for the training dataset; None when
    the config does not set it.

    NeMo RL gives data.train each key it lacks from data.default before it
    builds the dataset (update_single_dataset_config, nemo_rl/data/datasets/
    utils.py, called per dataset in examples/run_sft.py). The validation
    datasets take the same defaults, so a default stays in the profile, where
    the native emitter finds it, whether or not data.train sets the key.
    """
    train_key, default_key = f"data.train.{name}", f"data.default.{name}"
    if train_key in knobs.flat:
        if default_key in knobs.flat:
            knobs.execution(default_key, knobs.take(default_key), "data.train sets it for training")
        return train_key
    if default_key in knobs.flat:
        knobs.profile[default_key] = knobs.flat[default_key]
        return default_key
    return None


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


def is_data_file(data_path: str) -> bool:
    return os.path.splitext(data_path)[-1] in DATA_FILE_SUFFIXES


def _class_key(knobs: _Knobs, name: str, default, note: str, kind: type | tuple[type, ...] = object):
    """The value of a dataset key the class reads: the config's, recorded as a
    program knob, or the class's `default` when the config lacks the key. NeMo
    RL fills a default only for an absent key (update_single_dataset_config)
    and hands an explicit null to the class, so a null is refused here, as is
    a value that is not of `kind`."""
    key = _train_dataset_key(knobs, name)
    if key is None:
        return default
    value = knobs.take(key)
    if value is None:
        raise LiftError(f"{knobs.source}: {key} is null; NeMo RL passes the null to the dataset class")
    if isinstance(value, bool) or not isinstance(value, kind):
        raise LiftError(f"{knobs.source}: {key} is {value!r}, of type {type(value).__name__}")
    return knobs.program(key, value, note)


def _inert_keys(knobs: _Knobs, names: tuple[str, ...], reader: str) -> None:
    """Dataset keys the class accepts and does not read."""
    for name in names:
        key = _train_dataset_key(knobs, name)
        if key:
            knobs.execution(key, knobs.take(key), f"inert ({reader} does not read it)")


def _split(knobs: _Knobs, default: str, null_is_default: bool) -> tuple[str, str]:
    """The key that decides the split and the split, recorded once as a program
    knob, whether or not the config sets it."""
    key = _train_dataset_key(knobs, "split") or "data.train.split"
    value = knobs.take(key)
    if null_is_default:
        # load_dataset_from_path tests the split for truth: "" is no split either
        value = value or default
    elif value is None:
        if key in knobs.flat:
            raise LiftError(f"{knobs.source}: {key} is null; the dataset class indexes the splits with it")
        value = default
    return key, knobs.program(key, value)


def _less_held_out(knobs: _Knobs, source: ir.HubSource | ir.FileSource, default_size: float) -> ir.StreamExpr:
    """`source` less the rows the class holds out for validation
    (RawDataset.split_train_validation: train_test_split(test_size, seed), only
    when the size is above 0; a size of 1 or more is a row count)."""
    size = _class_key(knobs, "split_validation_size", default_size, "rows held out of training", kind=(int, float))
    if not size > 0:  # as upstream tests it: a NaN is no split either
        _inert_keys(knobs, ("seed",), "no rows are held out, so the class")
        return source
    seed = _class_key(knobs, "seed", DEFAULT_HOLDOUT_SEED, "seed of the held-out split", kind=int)
    return ir.Holdout(int(size) if size >= 1 else float(size), seed, ir.HoldoutPart.TRAIN, source)


def _squad(knobs: _Knobs) -> ir.Conversations:
    _, split = _split(knobs, "train", null_is_default=False)
    _inert_keys(knobs, ("data_path", "subset", "input_key", "output_key", "split_validation_size", "seed"), "squad")
    source = ir.HubSource(SQUAD_HUB_PATH, None, split, loc=knobs.loc("data.train"))
    return ir.Conversations(ir.NamedMapping(SQUAD_MAPPING), source)


def _openmathinstruct2(knobs: _Knobs) -> ir.Conversations:
    split_key, split = _split(knobs, "train_1M", null_is_default=False)
    if split not in OPENMATHINSTRUCT2_SPLITS:
        raise LiftError(
            f"{knobs.source}: {split_key} is {split!r}; OpenMathInstruct-2 has {', '.join(OPENMATHINSTRUCT2_SPLITS)}"
        )
    output_field = _class_key(knobs, "output_key", "expected_answer", "the assistant turn's field", kind=str)
    _inert_keys(knobs, ("data_path", "subset", "input_key"), "OpenMathInstruct-2")
    source = ir.HubSource(OPENMATHINSTRUCT2_HUB_PATH, None, split, loc=knobs.loc("data.train"))
    mapping = ir.PromptResponse(OPENMATHINSTRUCT2_INPUT_FIELD, output_field, messages_column_wins=False)
    return ir.Conversations(mapping, _less_held_out(knobs, source, default_size=0.05))


def _response_dataset(knobs: _Knobs) -> ir.Conversations:
    data_path = _class_key(knobs, "data_path", None, "the file or Hugging Face dataset the class reads", kind=str)
    if data_path is None:
        raise LiftError(f"{knobs.source}: dataset_name ResponseDataset needs data.train.data_path")
    subset_key = _train_dataset_key(knobs, "subset")
    subset = knobs.program(subset_key, knobs.take(subset_key), "Hugging Face config name") if subset_key else None
    split_key, split = _split(knobs, "train", null_is_default=True)
    source: ir.HubSource | ir.FileSource
    if is_data_file(data_path):
        if subset is not None:  # load_dataset_from_path asserts it, "" included
            raise LiftError(f"{knobs.source}: {subset_key} is set for the data file {data_path}; NeMo RL refuses it")
        if split != "train":
            raise LiftError(
                f"{knobs.source}: {split_key} is {split!r} for the data file {data_path}; a file has only train"
            )
        source = ir.FileSource(data_path, loc=knobs.loc("data.train"))
    else:
        # for a Hugging Face path the loader tests the subset for truth: "" is no config name
        source = ir.HubSource(data_path, subset or None, split, loc=knobs.loc("data.train"))
    mapping = ir.PromptResponse(
        _class_key(knobs, "input_key", "input", "the user turn's field", kind=str),
        _class_key(knobs, "output_key", "output", "the assistant turn's field", kind=str),
        messages_column_wins=True,  # ResponseDataset.__init__ maps only rows without a messages column
    )
    return ir.Conversations(mapping, _less_held_out(knobs, source, default_size=0))


# dataset_name -> the conversations its class yields. NeMo RL's registry (DATASET_REGISTRY,
# nemo_rl/data/datasets/response_datasets) holds more names; one not listed here is an unknown knob.
_DATASET_CLASSES = {
    "squad": _squad,
    "OpenMathInstruct-2": _openmathinstruct2,
    "ResponseDataset": _response_dataset,
}


def _training_dataset(knobs: _Knobs) -> ir.StreamExpr:
    if isinstance(knobs.flat.get("data.train"), list):
        # NeMo RL concatenates the list's datasets (merge_datasets); the term has no node for that
        knobs.unknown("data.train", knobs.take("data.train"), "several datasets, concatenated")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty="conversations of several datasets", loc=knobs.loc("data.train"))
    name_key = _train_dataset_key(knobs, "dataset_name")
    dataset_name = knobs.take(name_key) if name_key else None
    if dataset_name is None:
        raise LiftError(f"{knobs.source}: no dataset name in data.train.dataset_name or data.default.dataset_name")
    if dataset_name not in _DATASET_CLASSES:
        knobs.unknown(name_key, dataset_name, "dataset class not in the front-end's table")
        return ir.Hole(ir.HoleKind.UNKNOWN, ty=f"conversations of {dataset_name}", loc=knobs.loc(name_key))
    knobs.program(name_key, dataset_name)
    return _DATASET_CLASSES[dataset_name](knobs)


def _conversations(knobs: _Knobs) -> ir.StreamExpr:
    """The training conversations, or a hole for a dataset the table above does not hold."""
    conversations = _training_dataset(knobs)
    if "data.validation" in knobs.unread and knobs.flat["data.validation"] is None:
        knobs.take("data.validation")
        knobs.program("data.validation", None, "val derived from train split")
    return conversations


def _renderer(knobs: _Knobs) -> str:
    """The renderer's name. A chat template is named by a digest of its text;
    the text itself goes to the assets."""
    template = knobs.take("policy.tokenizer.chat_template")
    if template:
        renderer = "jinja:" + hashlib.sha256(str(template).encode()).hexdigest()[:8]
        knobs.assets[renderer] = str(template)
    else:
        renderer = "model_default"
    knobs.program("policy.tokenizer.chat_template", renderer, "renderer identity = template digest")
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


def _processor(knobs: _Knobs) -> None:
    processor = knobs.take("data.default.processor", default="sft_processor")
    if processor not in (None, "sft_processor"):
        knobs.unknown("data.default.processor", processor, "unknown processor")
    else:
        knobs.program("data.default.processor", processor)
    for key in ("data.default.prompt_file", "data.default.system_prompt_file"):
        value = knobs.take(key)
        if value:
            knobs.transform(key, value, "prompt injection -> renderer cfg")
        else:
            knobs.program(key, None)


def _stream(knobs: _Knobs, model: str) -> ir.BatchStream:
    conversations = _conversations(knobs)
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
    _processor(knobs)
    return ir.BatchStream(int(batch_size), int(epochs), int(seed) if shuffle else None, truncated)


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


def _horizon_and_checkpoints(knobs: _Knobs) -> tuple[int | None, ir.Checkpoints]:
    horizon = knobs.program(
        "sft.max_num_steps",
        knobs.take("sft.max_num_steps"),
        "min(epochs*len(loader), max_num_steps); len(loader) not static",
    )
    eval_every = knobs.program("sft.val_period", knobs.take("sft.val_period"))
    for key in ("sft.val_batches", "sft.val_global_batch_size", "sft.val_at_start", "sft.val_at_end"):
        knobs.transform(key, knobs.take(key), "eval workload mapping")
    knobs.execution("sft.val_micro_batch_size", knobs.take("sft.val_micro_batch_size"))
    save_every = None
    if knobs.take("checkpointing.enabled"):
        knobs.program("checkpointing.enabled", True)
        save_every = knobs.program("checkpointing.save_period", knobs.take("checkpointing.save_period"))
    else:
        knobs.program("checkpointing.enabled", False)
        knobs.take("checkpointing.save_period")
    knobs.take_execution_subtree("checkpointing.", "observability")
    checkpoints = ir.Checkpoints(
        eval_every=int(eval_every) if eval_every else None,
        save_every=int(save_every) if save_every else None,
        publish=ir.Publish.NONE,
    )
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
    knobs.take_execution_subtree("data.validation.", "eval data (T with sft.val_*)")


# --- the front-end -------------------------------------------------------------


def elaborate_sft(path: str) -> LiftResult:
    """Lifts the SFT config at `path`. The ledger lists the knobs in the order
    they are read here, and ends with the ones nothing read, as unknown."""
    config = resolve(load_config(path))
    if "sft" not in config:
        raise LiftError(f"{path}: not an SFT config (no top-level 'sft')")
    knobs = _Knobs(path, config)

    model = knobs.program("policy.model_name", knobs.take("policy.model_name", required=True))
    megatron_on = bool(knobs.take("policy.megatron_cfg.enabled"))
    knobs.program(
        "policy.megatron_cfg.enabled",
        megatron_on,
        "megatron execution path" if megatron_on else "inert engine block",
    )
    adapter = _adapter(knobs, megatron_on)
    stream = _stream(knobs, model)
    loss = _loss(knobs)
    optimizer, schedule = _megatron_optimizer(knobs) if megatron_on else _dtensor_optimizer(knobs)
    horizon, checkpoints = _horizon_and_checkpoints(knobs)
    _execution_knobs(knobs, megatron_on)
    for key in sorted(knobs.unread):
        knobs.unknown(key, knobs.flat[key], "unmapped")

    program = ir.Program(
        model_ref=str(model),
        adapter=adapter,
        stream=stream,
        loss=loss,
        opt=optimizer,
        lr=schedule,
        horizon=horizon,
        checkpoints=checkpoints,
        loc=ir.Loc(path, ""),
    )
    return LiftResult(source=path, program=program, profile=knobs.profile, ledger=knobs.ledger, assets=knobs.assets)
