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
  out (_dataset_config lists the cases).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import yaml

from lift import ir
from lift.pass_manager import AnalysisManager, EquivalenceLevel, Outcome
from lift.frontends.nemo_rl import (
    DEFAULT_HOLDOUT_SEED,
    OPENMATHINSTRUCT2_HUB_PATH,
    OPENMATHINSTRUCT2_INPUT_FIELD,
    OPENMATHINSTRUCT2_SPLITS,
    SQUAD_HUB_PATH,
    SQUAD_MAPPING,
    is_data_file,
)
from lift.stream import StreamLayers, stream_layers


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


def _dataset_config(layers: StreamLayers) -> dict | str:
    """The data.train mapping of the dataset class that yields the stream's
    conversations, or the reason no class the front-end knows does. It holds
    every key the class reads, None where the class's argument is None."""
    source, mapping, holdout = layers.source, layers.conversations.mapping, layers.holdout
    if holdout is not None and holdout.part is not ir.HoldoutPart.TRAIN:
        return "the framework trains on the training part of a split, never on the held-out part"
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
        return "no dataset class the emitter knows reads a messages column and nothing else"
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


def _flat_config(program: ir.Program, layers: StreamLayers) -> dict:
    """The config keys the program decides, apart from the chat template, the adapter and the training dataset."""
    optimizer, checkpoints, batches = program.opt, program.checkpoints, layers.batches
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
    if checkpoints.eval_every is not None:
        flat["sft.val_period"] = checkpoints.eval_every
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
        batches = program.stream
        if not isinstance(batches, ir.BatchStream):
            return Outcome.refused("stream has no batch boundary", program)
        layers = stream_layers(batches)
        if layers.truncate.policy != ir.OverlengthPolicy.MASK_OUT:
            return Outcome.refused(
                "overlength policy 'truncate' differs from the framework's "
                "inherent stub+mask_out behavior on over-length data",
                layers.truncate,
            )
        dataset_config = _dataset_config(layers)
        if isinstance(dataset_config, str):
            return Outcome.refused(dataset_config, layers.conversations)
        flat = _flat_config(program, layers)
        renderer = layers.render.renderer
        if renderer.startswith("jinja:"):
            template_text = self.assets.get(renderer)
            if template_text is None:
                return Outcome.refused(f"template text missing for {renderer}", layers.render)
            flat["policy.tokenizer.chat_template"] = template_text
        if program.adapter is not None:
            flat.update(_adapter_config(program.adapter))
        # execution knobs verbatim from the profile; a key the program decides wins, and the
        # training dataset is the program's alone
        profile = {key: value for key, value in self.profile.items() if not key.startswith("data.train.")}
        merged = {key: value for key, value in {**profile, **flat}.items() if value is not None}
        for key, value in dataset_config.items():
            # a null is written only where a data.default value would decide the key otherwise
            if value is not None or f"data.default.{key}" in merged:
                merged[f"data.train.{key}"] = value
        yaml_text = yaml.safe_dump(_nest(merged), sort_keys=True, default_flow_style=False)
        return Outcome.changed(NativeEmission("nemo_rl", merged, yaml_text))
