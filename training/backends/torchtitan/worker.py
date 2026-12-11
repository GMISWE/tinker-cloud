"""
One rank of a model's training group: a Ray actor holding one GPU and one TorchTitan TrainingEngine
with the whole model in it (FSDP shards the float32 weights over the ranks; compute is bfloat16).

What the engine does not do as Tinker asks, and this class does:

- Gradients add over forward_backward calls until the optimizer step. The engine zeroes them when a
  call starts, so the rank keeps the running sum and puts it back before the step.
- The loss is the sum of weights * -logprob, not a mean, and each call returns the log-probability
  of every target token (the engine's loss returns them as a metric).
- A forward computes no gradient and leaves the kept sum alone; the engine has no such call, so
  `forward` runs the model the way the engine's own validation does.
- Each step takes its AdamW values and clip norm from the request: they are written into the
  optimizer's parameter groups and the engine's clip setting before the step.

Lockstep: every pass and step is a collective over the ranks, so every rank gets every call, with a
microbatch of the same length (converter.py).

Rendezvous takes two calls: rank 0's rendezvous_address() picks a port on its node, then every
rank's setup() joins it and builds the model.
"""
import math
import os
import socket
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import ray
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import BaseLoss, compute_logprobs
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
# pyright reads `torchtitan.config` as this directory's config.py (the directory has the package's name)
from torchtitan.config import DebugConfig, TrainingConfig  # pyright: ignore[reportAttributeAccessIssue]
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config
from torchtitan.training_engine import TrainingEngine

from ...models.requests import AdamParams

# The engine seeds data order and dropout from it; this backend uses neither, the value only has to be one.
SEED = 0


@dataclass(kw_only=True, slots=True)
class WeightedMicrobatch(TokenizedTrainingMicrobatch):
    """The engine's microbatch with Tinker's per-token weights, which the loss reads."""
    weights: torch.Tensor

    def as_input_dict(self) -> Dict[str, Any]:
        return {**TokenizedTrainingMicrobatch.as_input_dict(self), "loss_kwargs": {"weights": self.weights}}


class WeightedLogprobLoss(BaseLoss):
    """sum(weights * -logprob) over the microbatch; the metric `logprobs` holds every position's."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        global_vocab_size: int

    def __init__(self, config: "WeightedLogprobLoss.Config") -> None:
        self.global_vocab_size = config.global_vocab_size

    def __call__(self, pred, labels, global_loss_token_counts=None, *, weights):  # type: ignore[override]
        logprobs = compute_logprobs(pred, labels, vocab_parallel_group=spmd_mesh_group("tp"),
                                    global_vocab_size=self.global_vocab_size)
        return -(weights * logprobs).sum(), {"logprobs": logprobs.detach()}


class TorchtitanWorker:
    def __init__(self, rank: int, num_ranks: int, snapshot: str, flavor: str, context_length: int,
                 pass_tokens: int, engine_dir: str):
        self.rank = rank
        self.num_ranks = num_ranks
        self.snapshot = snapshot
        self.flavor = flavor
        self.context_length = context_length
        self.pass_tokens = pass_tokens
        self.engine_dir = engine_dir
        self.kept: Optional[List[torch.Tensor]] = None   # the gradients' sum since the last step

    def rendezvous_address(self) -> Tuple[str, int]:
        assert self.rank == 0, "rank 0 hosts the rendezvous"
        host = ray.util.get_node_ip_address()
        with socket.socket() as s:
            s.bind((host, 0))
            return host, s.getsockname()[1]

    def setup(self, address: Tuple[str, int]) -> int:
        """Join the group, build the model and load the snapshot's weights. Returns the parameter
        count of the whole model."""
        # the engine forms the process group from these (torchtitan/distributed/utils.py, init_distributed)
        os.environ.update(RANK=str(self.rank), WORLD_SIZE=str(self.num_ranks), LOCAL_RANK="0",
                          MASTER_ADDR=address[0], MASTER_PORT=str(address[1]))
        parallelism = ParallelismConfig()
        model_config = build_model_config(self.flavor, seq_len=self.context_length, attn_backend="varlen",
                                          parallelism=parallelism)
        config = TrainingEngine.Config(
            loss=WeightedLogprobLoss.Config(global_vocab_size=decoder_vocab_size(model_config)),
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(pattern=r".*")]),
                lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0),
                max_norm=math.inf,
            ),
            training=TrainingConfig(
                num_tokens_per_microbatch_per_dp_rank=self.pass_tokens,
                max_context_length=self.context_length,
                # a pass's length changes from call to call, and a captured graph replays one length
                disable_cuda_graphs=True,
                dtype="float32",
                mixed_precision_param="bfloat16",
            ),
            parallelism=parallelism,
            checkpointer=CheckpointManager.Config(initial_load_in_hf=True, initial_load_path=self.snapshot),
            debug=DebugConfig(seed=SEED),
        )
        # engine_dir is the engine's own checkpoint folder: saves go where the caller names, and it is
        # new per group, because a checkpoint found there would win over the snapshot
        self.engine = TrainingEngine(config, model_config=model_config, max_num_documents=None,
                                     output_dir=self.engine_dir)
        self.engine.initialize(hf_assets_path=self.snapshot)
        self.engine.load_checkpoint()
        self.model = self.engine.model_parts[0]
        return sum(p.numel() for p in self.model.parameters())

    def _microbatch(self, shard: Dict[str, torch.Tensor]) -> WeightedMicrobatch:
        return WeightedMicrobatch(
            input=shard["input"], labels=shard["labels"], weights=shard["weights"], positions=shard["positions"],
            padding_mask=shard["padding_mask"], loss_token_counts=shard["used"], routing_token_counts=shard["used"])

    def forward_backward(self, shard: Dict[str, torch.Tensor], global_tokens: int) -> torch.Tensor:
        """One microbatch forward and backward; the gradient joins the kept sum. Returns the [S]
        log-probabilities. `global_tokens` is the pass's token count over every rank."""
        result = self.engine.forward_backward(
            microbatch_groups=[[self._microbatch(shard)]],
            global_loss_token_counts=torch.tensor(global_tokens),
            global_routing_token_counts=torch.tensor([global_tokens]),
        )
        with torch.no_grad():
            grads = [self._grad(name, p) for name, p in self.model.named_parameters()]
            if self.kept is None:
                self.kept = [g.detach().clone() for g in grads]
            else:
                for kept, g in zip(self.kept, grads, strict=True):
                    kept.add_(g)
        return result.loss_metrics[0][0]["logprobs"].float().cpu()

    @staticmethod
    def _grad(name: str, p: torch.nn.Parameter) -> torch.Tensor:
        if p.grad is None:
            raise RuntimeError(f"parameter {name} received no gradient in the pass")
        return p.grad

    @torch.no_grad()
    def forward(self, shard: Dict[str, torch.Tensor]) -> torch.Tensor:
        """One microbatch forward, as the engine's validation runs the model (eval mode, no gradient).
        Returns the [S] log-probabilities."""
        engine = self.engine
        modes = [(m, m.training) for m in self.model.modules()]
        self.model.eval()
        try:
            input_dict = self._microbatch(shard).to_input_dict(engine.device.type)
            with engine.parallelism_context.activate_spmd():
                inputs, labels, model_kwargs, loss_kwargs = self.model.preprocess_inputs(
                    input_dict, parallelism_context=engine.parallelism_context,
                    parallelism=engine.config.parallelism, max_num_documents=None,
                    max_context_length=self.context_length)
                pred = self.model(inputs, **model_kwargs)
                _, metrics = engine.loss_fn(pred, labels, **loss_kwargs)
        finally:
            for module, training in modes:
                module.training = training
        return metrics["logprobs"].float().cpu()

    def optim_step(self, params: AdamParams) -> float:
        """One AdamW step on the kept gradient sum with the request's values. Returns the gradient
        norm before the clip."""
        if self.kept is None:
            raise RuntimeError("no gradient is kept: no forward_backward ran since the last step")
        with torch.no_grad():
            for kept, (name, p) in zip(self.kept, self.model.named_parameters(), strict=True):
                self._grad(name, p).copy_(kept)
        self.kept = None
        for optimizer in self.engine.optim.optimizers:
            for group in optimizer.param_groups:
                group.update(lr=params.learning_rate, betas=(params.beta1, params.beta2), eps=params.eps,
                             weight_decay=params.weight_decay)
        # 0 is the wire's "no clip"; the engine reads the value at each step (components/optim/optim.py, _update)
        self.engine.optim.config.max_norm = params.grad_clip_norm if params.grad_clip_norm > 0 else math.inf
        return float(self.engine.optim_step())

    def _state(self, optimizer: bool) -> Dict[str, Any]:
        state: Dict[str, Any] = {"model": self.model.state_dict()}
        if optimizer:
            state["optimizer"] = self.engine.optim.optimizers.state_dict()
        return state

    def save(self, path: str) -> None:
        """The model's weights and the optimizer's state at `path`; a collective, every rank writes its shards."""
        dcp.save(self._state(optimizer=True), checkpoint_id=path)

    def load(self, path: str, optimizer: bool) -> None:
        """The weights saved at `path` and, when asked, the optimizer's state; a collective. The kept
        gradient sum stays."""
        state = self._state(optimizer)
        dcp.load(state, checkpoint_id=path)
        self.model.load_state_dict(state["model"])
        if optimizer:
            self.engine.optim.optimizers.load_state_dict(state["optimizer"])
