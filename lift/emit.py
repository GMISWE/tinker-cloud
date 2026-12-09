"""Lowers a Program with no holes onto the tinker surface, in two passes.

convert-trainir-to-op-stream: Program -> SelectResult, the shape of the
operations one training step submits.
convert-op-stream-to-recipe: SelectResult -> EmitResult, the keyword arguments
of the cookbook's supervised training config, the Adam parameters, the dataset
spec (with the cookbook dataset builder that yields the training rows, where
one does), and the obligations: what the surface cannot yet take from the
program.

An emission with obligations is a report, not a runnable program; the caller
decides how each obligation is met and records that decision.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum

from lift import ir
from lift.pass_manager import AnalysisManager, EquivalenceLevel, Outcome
from lift.passes import ScheduleFoldWarmupPass, default_registry
from lift.dataset import DatasetLayers, dataset_layers, with_conversations


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


class ObligationKind(StrEnum):
    SURFACE = "surface"  # the tinker operations themselves lack it (full fine-tuning)
    RECIPE_GAP = "recipe-gap"  # the cookbook's training config has no knob for it
    DATASET = "dataset"  # no cookbook dataset builder, or its common config, makes the program's dataset


@dataclass(frozen=True)
class Obligation:
    kind: ObligationKind
    fieldname: str
    detail: str


@dataclass(frozen=True)
class OpStreamTemplate:
    horizon: int
    batch_size: int
    step_ops: tuple[str, ...]  # per training step, in submission order
    publish: str
    save_every: int
    eval_every: int
    note: str = "fwd_bwd+optim_step submitted back-to-back; a server that buffers them runs the same stream"


@dataclass(frozen=True)
class SelectResult:
    program: ir.Program
    template: OpStreamTemplate

    @property
    def hash(self) -> str:
        return _digest({"p": self.program.hash, "t": asdict(self.template)})


@dataclass(frozen=True)
class EmitResult:
    config_kwargs: dict
    adam_params: dict
    dataset_spec: dict
    obligations: tuple[Obligation, ...] = field(default_factory=tuple)
    profile: dict = field(default_factory=dict)

    @property
    def hash(self) -> str:
        return _digest(
            {
                "c": self.config_kwargs,
                "a": self.adam_params,
                "d": self.dataset_spec,
                "o": [asdict(obligation) for obligation in self.obligations],
            }
        )

    @property
    def runnable(self) -> bool:
        return not self.obligations


class SelectPass:
    name = "convert-trainir-to-op-stream"
    level = EquivalenceLevel.E0

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        holes = ir.holes(program)
        if holes:
            return Outcome.refused(f"{len(holes)} unfilled hole(s); selection needs a closed term", holes[0])
        if program.horizon is None:
            return Outcome.refused("no horizon; the op stream is unbounded", program)
        batches = program.train_dataset
        if not isinstance(batches, ir.Batches):
            return Outcome.refused("the training dataset has no batch boundary", program)
        template = OpStreamTemplate(
            horizon=program.horizon,
            batch_size=batches.batch_size,
            step_ops=("forward_backward", "optim_step"),
            publish=program.checkpoints.publish.value,
            save_every=program.checkpoints.save_every or 0,
            eval_every=program.checkpoints.eval_every or 0,
        )
        return Outcome.changed(SelectResult(program, template))


_SCHEDULE_NAMES = {ir.ConstLR: "constant", ir.LinearLR: "linear"}


def _adapter_obligations(adapter: ir.Lora | None) -> list[Obligation]:
    if adapter is None:
        return [
            Obligation(
                ObligationKind.SURFACE, "adapter", "full finetune: tinker clients are LoRA-only; supply a rank"
            )
        ]
    obligations = []
    if adapter.alpha != adapter.rank:
        obligations.append(
            Obligation(
                ObligationKind.SURFACE,
                "lora_alpha",
                f"alpha={adapter.alpha} != r={adapter.rank}; tinker pins its own alpha convention",
            )
        )
    if adapter.targets:
        obligations.append(
            Obligation(
                ObligationKind.SURFACE,
                "lora_targets",
                "arbitrary target-module lists not exposed; LoraConfig has only "
                "coarse flags (train_mlp/train_attn/train_unembed)",
            )
        )
    return obligations


def _optimizer_obligations(optimizer: ir.AdamW) -> list[Obligation]:
    obligations = []
    if optimizer.weight_decay:
        obligations.append(
            Obligation(
                ObligationKind.RECIPE_GAP, "weight_decay", "AdamParams.weight_decay exists; Config exposes no knob"
            )
        )
    if optimizer.grad_clip_norm is not None:
        obligations.append(
            Obligation(
                ObligationKind.RECIPE_GAP, "grad_clip_norm", "AdamParams.grad_clip_norm exists; Config exposes no knob"
            )
        )
    return obligations


def _builder(layers: DatasetLayers) -> dict | None:
    """The cookbook dataset builder (tinker_cookbook/supervised/data.py) that
    yields the rows of the training dataset, as its class name and its
    arguments; None when neither builder does.

    FromConversationFileBuilder reads a JSON-lines file whose rows hold
    `messages`, and holds out the first test_size rows of shuffle(shuffle_seed),
    the rows of a Holdout with a row count. InterleavedChatDatasetBuilder with
    one source reads one column of a Hugging Face dataset; it splits by another
    draw, so it serves no Holdout. Neither reads a tools column."""
    mapping, source, holdout = layers.conversations.mapping, layers.source, layers.holdout
    if not isinstance(mapping, ir.MessagesColumn) or mapping.tools_column is not None or layers.take is not None:
        return None
    if isinstance(source, ir.HubSource):
        if holdout is not None:
            return None
        hub_source = {"path": source.path, "name": source.name, "split": source.split, "message_field": mapping.column}
        return {"class": "InterleavedChatDatasetBuilder", "sources": [hub_source]}
    if mapping.column != "messages" or not source.path.endswith(".jsonl"):
        return None
    if holdout is None:
        return {"class": "FromConversationFileBuilder", "file_path": source.path, "test_size": 0}
    if holdout.part is not ir.HoldoutPart.TRAIN or not isinstance(holdout.size, int):
        return None
    return {
        "class": "FromConversationFileBuilder",
        "file_path": source.path,
        "test_size": holdout.size,
        "shuffle_seed": holdout.seed,
    }


def _dataset_obligations(layers: DatasetLayers, builder: dict | None) -> list[Obligation]:
    """What the user owes for the training dataset: its builder when the
    cookbook has none for it, and what no builder's common config can take."""
    obligations = []
    if builder is None:
        obligations.append(
            Obligation(
                ObligationKind.DATASET,
                "dataset_builder",
                f"needs a SupervisedDatasetBuilder adapter for {layers.source.path}",
            )
        )
    if layers.truncate.policy is ir.OverlengthPolicy.MASK_OUT:
        obligations.append(
            Obligation(
                ObligationKind.DATASET,
                "overlength_policy",
                "the cookbook cuts an over-length sample; the program stubs it and keeps it out of the loss",
            )
        )
    renderer = layers.render.renderer
    if renderer == "model_default" or renderer.startswith("jinja:"):
        obligations.append(
            Obligation(
                ObligationKind.DATASET, "renderer", f"no cookbook renderer is known to give the tokens of {renderer}"
            )
        )
    return obligations


def _evaluation_obligations(program: ir.Program, layers: DatasetLayers, builder: dict | None) -> list[Obligation]:
    """What the cookbook cannot do for the evaluation. Its loop scores the rows
    its builder holds out, all of them, before step 0 and after every
    eval_every-th step short of the last (tinker_cookbook/supervised/train.py:464)."""
    obligations = []
    checkpoints, eval_dataset = program.checkpoints, program.eval_dataset
    if builder is not None and layers.holdout is not None:
        # the builder holds rows out, and the loop scores them
        held_out = replace(layers.conversations, inner=replace(layers.holdout, part=ir.HoldoutPart.HELD_OUT))
        as_the_program = eval_dataset is not None and eval_dataset.hash == with_conversations(layers.truncate, held_out).hash
    else:
        as_the_program = eval_dataset is None
    if not as_the_program:
        obligations.append(
            Obligation(
                ObligationKind.DATASET,
                "eval_dataset",
                "the cookbook scores every row its builder holds out, and no other evaluation dataset",
            )
        )
    if eval_dataset is None:
        return obligations
    assert program.horizon is not None  # the selection refused a program without one
    at_the_cookbooks_steps = (
        checkpoints.eval_at_start
        and checkpoints.eval_every is not None
        and not checkpoints.eval_at_end
        and program.horizon % checkpoints.eval_every != 0
    )
    if not at_the_cookbooks_steps:
        obligations.append(
            Obligation(
                ObligationKind.RECIPE_GAP,
                "eval_timing",
                "the cookbook evaluates before step 0 and after every eval_every-th step short of the last, "
                "and at no other point",
            )
        )
    return obligations


def _dataset_spec(program: ir.Program, batches: ir.Batches, layers: DatasetLayers, builder: dict | None) -> dict:
    spec = {
        "source": layers.source.canon(),
        "conversations": layers.conversations.mapping.canon(),
        "renderer": layers.render.renderer,
        "train_on": layers.render.train_on,
        "tokenizer": layers.tokenize.tokenizer,
        "add_bos": layers.tokenize.add_bos,
        "add_eos": layers.tokenize.add_eos,
        "max_length": layers.truncate.max_len,
        "overlength_policy": layers.truncate.policy.value,
        "batch_size": batches.batch_size,
        "epochs": batches.epochs,
        "seed": batches.seed,
        "eval_dataset": program.eval_dataset.canon() if program.eval_dataset is not None else None,
    }
    if layers.holdout is not None:
        holdout = layers.holdout
        spec["holdout"] = {"size": holdout.size, "seed": holdout.seed, "part": holdout.part.value}
    if layers.take is not None:
        spec["take"] = layers.take.rows
    if builder is not None:
        spec["builder"] = builder
    return spec


class EmitPass:
    name = "convert-op-stream-to-recipe"
    level = EquivalenceLevel.E0

    def run(self, selected: SelectResult, analyses: AnalysisManager, options: dict) -> Outcome:
        program = selected.program
        schedule_name = _SCHEDULE_NAMES.get(type(program.lr))
        if schedule_name is None:
            return Outcome.refused(
                f"schedule {type(program.lr).__name__} not on the recipe surface "
                f"(run {ScheduleFoldWarmupPass.name} first if the warmup is degenerate)",
                program.lr,
            )
        batches = program.train_dataset
        assert isinstance(batches, ir.Batches)
        layers = dataset_layers(batches)
        optimizer = program.opt
        builder = _builder(layers)
        obligations = (
            _adapter_obligations(program.adapter)
            + _optimizer_obligations(optimizer)
            + _dataset_obligations(layers, builder)
            + _evaluation_obligations(program, layers, builder)
        )
        config_kwargs = {
            "model_name": program.model_ref,
            "learning_rate": program.lr.base,  # type: ignore[union-attr]
            "lr_schedule": schedule_name,
            "num_epochs": batches.epochs,
            "max_steps": program.horizon,
            "save_every": selected.template.save_every,
            "eval_every": selected.template.eval_every,
            "adam_beta1": optimizer.beta1,
            "adam_beta2": optimizer.beta2,
            "adam_eps": optimizer.eps,
        }
        if program.adapter is not None:
            config_kwargs["lora_rank"] = program.adapter.rank
        adam_params = {
            "beta1": optimizer.beta1,
            "beta2": optimizer.beta2,
            "eps": optimizer.eps,
            "weight_decay": optimizer.weight_decay,
            "grad_clip_norm": optimizer.grad_clip_norm if optimizer.grad_clip_norm is not None else 0.0,
        }
        return Outcome.changed(
            EmitResult(
                config_kwargs,
                adam_params,
                _dataset_spec(program, batches, layers, builder),
                tuple(obligations),
                dict(options.get("profile", {})),
            )
        )


EMIT_PIPELINE = "convert-trainir-to-op-stream,convert-op-stream-to-recipe"


def emit_registry() -> dict:
    registry = default_registry()
    for pass_ in (SelectPass(), EmitPass()):
        registry[pass_.name] = pass_
    return registry
