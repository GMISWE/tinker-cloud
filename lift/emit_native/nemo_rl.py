"""TrainIR -> a NeMo RL SFT yaml: the front-end's table read from the program
back to the config. What the framework cannot express is refused:

- the loss must be what NLLLoss computes, the mean over all tokens (in that
  form or as loss-canonicalize leaves it); the framework's loss is fixed, so
  any other weighting has no config;
- the DTensor SFT path has no learning-rate scheduler, so only a constant rate
  has a config (the cookbook's default "linear" does not);
- Truncate.policy must be mask_out: that is what the framework does with an
  over-length sample, and a program that truncates differs on such data.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import yaml

from lift import ir
from lift.pass_manager import AnalysisManager, EquivalenceLevel, Outcome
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


def _flat_config(program: ir.Program, layers: StreamLayers) -> dict:
    """The config keys the program decides, chat template and adapter apart."""
    dataset_name, _, split = layers.source.ref.rpartition(":")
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
        "data.train.dataset_name": dataset_name,
        "data.train.split": split,
        "data.add_bos": layers.tokenize.add_bos,
        "data.add_eos": layers.tokenize.add_eos,
        "data.max_input_seq_length": layers.truncate.max_len,
        "data.shuffle": batches.seed is not None,
        "sft.max_num_epochs": batches.epochs,
        "sft.max_num_steps": program.horizon,
        "checkpointing.enabled": checkpoints.save_every is not None,
    }
    if layers.source.path is not None:
        flat["data.train.data_path"] = layers.source.path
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
        flat = _flat_config(program, layers)
        renderer = layers.render.renderer
        if renderer.startswith("jinja:"):
            template_text = self.assets.get(renderer)
            if template_text is None:
                return Outcome.refused(f"template text missing for {renderer}", layers.render)
            flat["policy.tokenizer.chat_template"] = template_text
        if program.adapter is not None:
            flat.update(_adapter_config(program.adapter))
        # execution knobs verbatim from the profile; a key the program decides wins
        merged = {**self.profile, **flat}
        merged = {key: value for key, value in merged.items() if value is not None}
        yaml_text = yaml.safe_dump(_nest(merged), sort_keys=True, default_flow_style=False)
        return Outcome.changed(NativeEmission("nemo_rl", merged, yaml_text))
