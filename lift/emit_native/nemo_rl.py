"""TrainIR -> a NeMo RL SFT yaml: the front-end's table read from the program
back to the config. What the framework cannot express is refused:

- the loss must be what NLLLoss computes, the mean over all tokens (in that
  form or as loss-canonicalize leaves it); the framework's loss is fixed, so
  any other weighting has no config;
- the DTensor SFT path has no learning-rate scheduler, so only a constant rate
  has a config (the cookbook's default "linear" does not);
- Truncate.policy must be mask_out: that is what the framework does with an
  over-length sample, and a program that truncates differs on such data;
- the conversations must be what one of the framework's dataset classes the
  front-end knows yields from that source, less the rows that class can hold
  out (_dataset_config lists the cases);
- the evaluation dataset must be one set the framework scores with the
  training dataset's rendering: the rows the training class holds out, or one
  dataset of its own beside a training class that holds none out
  (_evaluation_config lists the cases);
- a chat template is written inline, so its text must be what the framework
  reads as inline text: text that is the model-template sentinel or ends in
  .jinja (as a template file's contents can) has no config.

Every dataset is written with the processor whose rules the term's Render and
Truncate hold. The evaluation side is the term's alone: no key of it comes
from the profile, apart from the batch size the cap is divided by.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import yaml

from lift import ir
from lift.pass_manager import AnalysisManager, EquivalenceLevel, Outcome
from lift.dataset import DatasetLayers, dataset_layers, with_conversations
from lift.frontends.nemo_rl import (
    DEFAULT_HOLDOUT_SEED,
    OPENAI_FORMAT_FILE_SUFFIXES,
    OPENMATHINSTRUCT2_HUB_PATH,
    OPENMATHINSTRUCT2_INPUT_FIELD,
    OPENMATHINSTRUCT2_SPLITS,
    SFT_PROCESSOR,
    SQUAD_HUB_PATH,
    SQUAD_MAPPING,
    VAL_BATCH_SIZE_KEY,
    chat_template_reading,
    is_data_file,
)


@dataclass(frozen=True)
class NativeEmission:
    framework: str
    flat: dict  # the config as dotted key -> value
    yaml_text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.yaml_text.encode()).hexdigest()


def _loss_is_native(loss: ir.LossExpr) -> bool:
    if not isinstance(loss, ir.Reduce) or not isinstance(loss.over, ir.Tokens):
        return False
    if not isinstance(loss.of, ir.PerTokenLoss) or loss.of.op != "ce":
        return False
    if loss.agg is ir.Agg.MEAN:
        return isinstance(loss.denom, ir.Count) and isinstance(loss.denom.over, ir.Tokens)
    # the same mean after loss-canonicalize: a sum weighted by DataWeight / Count(Tokens)
    if loss.agg is ir.Agg.SUM and isinstance(loss.weight, ir.ScaledWeight):
        weight = loss.weight
        return (
            isinstance(weight.base, ir.DataWeight)
            and isinstance(weight.denom, ir.Count)
            and isinstance(weight.denom.over, ir.Tokens)
        )
    return False


def _nest(flat: dict) -> dict:
    """{"a.b": 1} -> {"a": {"b": 1}}."""
    nested: dict = {}
    for dotted, value in flat.items():
        level = nested
        parts = dotted.split(".")
        for part in parts[:-1]:
            level = level.setdefault(part, {})
        level[parts[-1]] = value
    return nested


def _dataset_config(layers: DatasetLayers) -> dict | str:
    """The mapping (data.train, or a data.validation dataset) of the dataset
    class that yields the dataset's conversations, or the reason no class the
    front-end knows does. It holds every key the class reads, None where the
    class's argument is None."""
    source, mapping, holdout = layers.source, layers.conversations.mapping, layers.holdout
    if holdout is not None and holdout.part is not ir.HoldoutPart.TRAIN:
        return "a dataset class yields the training part of its split, never the held-out part alone"
    held_out = {
        "split_validation_size": holdout.size if holdout is not None else 0,
        "seed": holdout.seed if holdout is not None else DEFAULT_HOLDOUT_SEED,
    }
    # the Hugging Face path when the source is a dataset's default config, as the fixed classes read it
    hub_path = source.path if isinstance(source, ir.HubSource) and source.name is None else None
    split = source.split if isinstance(source, ir.HubSource) else "train"
    if isinstance(mapping, ir.NamedMapping):
        if mapping.name != SQUAD_MAPPING or hub_path != SQUAD_HUB_PATH:
            return f"no dataset class maps rows of {source.path} by {mapping.name}"
        if holdout is not None:
            return "the squad dataset class holds no rows out"
        return {"dataset_name": "squad", "split": split}
    if isinstance(mapping, ir.MessagesColumn):
        if not isinstance(source, ir.FileSource) or not source.path.endswith(OPENAI_FORMAT_FILE_SUFFIXES):
            return f"the openai_format class reads one JSON file, which {source.path} is not"
        if holdout is not None:
            return "the openai_format dataset class holds no rows out"
        config = {
            "dataset_name": "openai_format",
            "data_path": source.path,
            "chat_key": mapping.column,
            "tool_key": mapping.tools_column,
            "system_key": None,
            "system_prompt": None,
        }
        if mapping.tools_column is not None and source.path.endswith(".jsonl"):
            # with tools, the loader that reads a JSON-lines file line by line gives the file's
            # rows under any library version; it cannot read a .json file that is one document
            config["use_preserving_dataset"] = True
        return config
    if not isinstance(mapping, ir.PromptResponse):
        raise TypeError(f"not a row mapping: {type(mapping).__name__}")
    if not mapping.messages_column_wins:
        if (
            mapping.input_field != OPENMATHINSTRUCT2_INPUT_FIELD
            or hub_path != OPENMATHINSTRUCT2_HUB_PATH
            or split not in OPENMATHINSTRUCT2_SPLITS
        ):
            return "only the OpenMathInstruct-2 class maps two fields without looking for a messages column"
        return {"dataset_name": "OpenMathInstruct-2", "split": split, "output_key": mapping.output_field, **held_out}
    # ResponseDataset decides file or Hugging Face path by the suffix alone
    if isinstance(source, ir.FileSource) != is_data_file(source.path):
        return f"the framework reads {source.path} as the other kind of source, by its suffix"
    return {
        "dataset_name": "ResponseDataset",
        "data_path": source.path,
        "subset": source.name if isinstance(source, ir.HubSource) else None,
        "split": split,
        "input_key": mapping.input_field,
        "output_key": mapping.output_field,
        **held_out,
    }


# The one key a null is always written for: its class default is a column name, not null.
_NULL_IS_NOT_THE_CLASS_DEFAULT = "tool_key"


def _dataset_keys(prefix: str, dataset_config: dict, profile: dict) -> dict:
    """One dataset's mapping as config keys under `prefix`, with its processor."""
    keys = {
        f"{prefix}.{key}": value
        for key, value in dataset_config.items()
        # a null is written only where the class default or a data.default value would decide the key otherwise
        if value is not None or key == _NULL_IS_NOT_THE_CLASS_DEFAULT or profile.get(f"data.default.{key}") is not None
    }
    return {**keys, f"{prefix}.processor": SFT_PROCESSOR}


def _evaluation_config(program: ir.Program, train: DatasetLayers, profile: dict) -> tuple[dict, dict | None] | Outcome:
    """The sft.val_* keys that score the program's evaluation dataset and its
    data.validation mapping (None: the config needs none), or the refusal. A
    cap on the rows is written in batches of the profile's evaluation batch
    size, which a profile used with a capped dataset must hold."""
    checkpoints = program.checkpoints
    if program.eval_dataset is None:
        # the framework scores the rows a training class holds out unless every trigger is off
        return {"sft.val_period": 0, "sft.val_at_start": False, "sft.val_at_end": False}, None
    evaluated = dataset_layers(program.eval_dataset)
    if with_conversations(program.train_dataset, evaluated.conversations).hash != program.eval_dataset.hash:
        return Outcome.refused(
            "the framework renders, tokenizes and truncates the evaluation rows as the training rows",
            program.eval_dataset,
        )
    flat = {
        "sft.val_period": checkpoints.eval_every or 0,
        "sft.val_at_start": checkpoints.eval_at_start,
        "sft.val_at_end": checkpoints.eval_at_end,
        "sft.val_batches": 0,
    }
    if evaluated.take is not None:
        size = profile[VAL_BATCH_SIZE_KEY]
        if evaluated.take.rows <= 0:
            return Outcome.refused("the framework reads a cap of no rows as no cap", evaluated.take)
        if evaluated.take.rows % size:
            return Outcome.refused(
                f"the framework scores whole batches: {evaluated.take.rows} rows are no multiple of "
                f"{VAL_BATCH_SIZE_KEY} {size}",
                evaluated.take,
            )
        flat["sft.val_batches"] = evaluated.take.rows // size
    if evaluated.holdout is not None and evaluated.holdout.part is ir.HoldoutPart.HELD_OUT:
        training_part = replace(evaluated.holdout, part=ir.HoldoutPart.TRAIN)
        if (
            train.holdout is None
            or training_part.hash != train.holdout.hash
            or evaluated.conversations.mapping.hash != train.conversations.mapping.hash
        ):
            return Outcome.refused(
                "the framework scores the held-out part only of the split its training dataset makes",
                evaluated.conversations,
            )
        return flat, None
    if train.holdout is not None:
        return Outcome.refused(
            "the framework would score the rows the training dataset holds out with this dataset, concatenated",
            evaluated.conversations,
        )
    validation = _dataset_config(evaluated)
    if isinstance(validation, str):
        return Outcome.refused(validation, evaluated.conversations)
    return flat, validation


def _flat_config(program: ir.Program, batches: ir.Batches, layers: DatasetLayers) -> dict:
    """The config keys the program decides, apart from the chat template, the adapter, the datasets and the evaluation."""
    optimizer, checkpoints = program.opt, program.checkpoints
    flat: dict = {
        "policy.model_name": program.model_ref,
        "policy.tokenizer.name": layers.tokenize.tokenizer,
        "policy.train_global_batch_size": batches.batch_size,
        "policy.optimizer.name": "torch.optim.AdamW",
        "policy.optimizer.kwargs.lr": program.lr.base,  # type: ignore[union-attr]
        "policy.optimizer.kwargs.weight_decay": optimizer.weight_decay,
        "policy.optimizer.kwargs.betas": [optimizer.beta1, optimizer.beta2],
        "policy.optimizer.kwargs.eps": optimizer.eps,
        "policy.max_grad_norm": optimizer.grad_clip_norm,
        "data.add_bos": layers.tokenize.add_bos,
        "data.add_eos": layers.tokenize.add_eos,
        "data.max_input_seq_length": layers.truncate.max_len,
        "data.shuffle": batches.seed is not None,
        "sft.max_num_epochs": batches.epochs,
        "sft.max_num_steps": program.horizon,
        "checkpointing.enabled": checkpoints.save_every is not None,
    }
    if batches.seed is not None:
        flat["sft.seed"] = batches.seed
    if checkpoints.save_every is not None:
        flat["checkpointing.save_period"] = checkpoints.save_every
    return flat


def _adapter_config(adapter: ir.Lora) -> dict:
    return {
        "policy.dtensor_cfg.lora_cfg.enabled": True,
        "policy.dtensor_cfg.lora_cfg.dim": adapter.rank,
        "policy.dtensor_cfg.lora_cfg.alpha": adapter.alpha,
        "policy.dtensor_cfg.lora_cfg.match_all_linear": not adapter.targets,
        "policy.dtensor_cfg.lora_cfg.target_modules": list(adapter.targets),
    }


class EmitNativeNemoRLPass:
    name = "convert-trainir-to-nemo-rl"
    level = EquivalenceLevel.E0

    def __init__(self, profile: dict | None = None, assets: dict | None = None):
        self.profile = dict(profile or {})
        self.assets = dict(assets or {})

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        holes = ir.holes(program)
        if holes:
            return Outcome.refused("open term", holes[0])
        if not _loss_is_native(program.loss):
            return Outcome.refused(
                "loss not expressible by NLLLoss (global-token mean); "
                "weighted per-token losses have no config in the framework",
                program.loss,
            )
        if not isinstance(program.lr, ir.ConstLR):
            return Outcome.refused(
                f"{type(program.lr).__name__}: dtensor SFT path has no LR scheduler; "
                "only constant LR is expressible",
                program.lr,
            )
        batches = program.train_dataset
        if not isinstance(batches, ir.Batches):
            return Outcome.refused("the training dataset has no batch boundary", program)
        layers = dataset_layers(batches)
        if layers.take is not None:
            return Outcome.refused("the framework has no cap on the rows it trains on", layers.take)
        if layers.truncate.policy != ir.OverlengthPolicy.MASK_OUT:
            return Outcome.refused(
                "overlength policy 'truncate' differs from the framework's "
                "inherent stub+mask_out behavior on over-length data",
                layers.truncate,
            )
        dataset_config = _dataset_config(layers)
        if isinstance(dataset_config, str):
            return Outcome.refused(dataset_config, layers.conversations)
        evaluation = _evaluation_config(program, layers, self.profile)
        if isinstance(evaluation, Outcome):
            return evaluation
        evaluation_flat, validation_config = evaluation
        flat = {**_flat_config(program, batches, layers), **evaluation_flat}
        renderer = layers.render.renderer
        if renderer.startswith("jinja:"):
            template_text = self.assets.get(renderer)
            if template_text is None:
                return Outcome.refused(f"template text missing for {renderer}", layers.render)
            if "${" in template_text:
                return Outcome.refused(
                    "the framework applies config interpolation to inline template text, not file contents",
                    layers.render,
                )
            reading = chat_template_reading(template_text)
            if reading != "inline":
                read_as = "the model-template sentinel" if reading == "default" else "a template file path"
                return Outcome.refused(
                    f"the framework reads the template text {template_text!r} as {read_as}, not as a template",
                    layers.render,
                )
            flat["policy.tokenizer.chat_template"] = template_text
        if program.adapter is not None:
            flat.update(_adapter_config(program.adapter))
        # execution knobs verbatim from the profile; a key the program decides wins, and the
        # two datasets are the program's alone
        profile = {
            key: value
            for key, value in self.profile.items()
            if key.split(".")[:2] not in (["data", "train"], ["data", "validation"])
        }
        merged = {key: value for key, value in {**profile, **flat}.items() if value is not None}
        merged.update(_dataset_keys("data.train", dataset_config, profile))
        if validation_config is not None:
            merged.update(_dataset_keys("data.validation", validation_config, profile))
        yaml_text = yaml.safe_dump(_nest(merged), sort_keys=True, default_flow_style=False)
        return Outcome.changed(NativeEmission("nemo_rl", merged, yaml_text))
