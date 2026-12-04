"""A group of AutomodelWorker ranks as Ray actors, driven as the backend drives them.

Every worker op is a collective: it runs on every rank, or the group hangs. The method each runs one on
every rank; fwd_bwd, optim, lora and optimizer_state also shard the batch, check the ranks agree, or take
rank 0's gathered copy. Imported by the GPU tests only.
"""

import ray
import torch

from tinkercloud.training.backends.automodel.config import AutomodelConfig
from tinkercloud.training.backends.automodel.converter import shard
from tinkercloud.training.backends.automodel.lora import LoraSpec
from tinkercloud.training.backends.automodel.worker import AutomodelWorker
from tinkercloud.training.models.requests import OptimParams


class Group:
    """config.train_gpus ranks of worker_cls on model, built with the LoRA spec lora; the tenants
    {name: (seed, LoraSpec)} are added in order (the last one is live). Every op names its tenant.

    worker_cls may be an AutomodelWorker subclass with probe methods (call them through each).
    Define it inside the test function: Ray's cloudpickle pickles a locally defined class by value
    and an importable one by reference (ray.cloudpickle's _should_pickle_by_reference), so the actor
    process never imports the test module, as long as the probe's methods read no function or class
    defined at the test module's top level.
    """

    def __init__(self, model: str, lora: LoraSpec, config: AutomodelConfig,
                 tenants: dict[str, tuple[int, LoraSpec]], worker_cls: type[AutomodelWorker] = AutomodelWorker):
        cls = ray.remote(num_gpus=1, num_cpus=1)(worker_cls)
        self.n = config.train_gpus
        self.ranks = [cls.remote(r, model, lora, config) for r in range(self.n)]
        addr = ray.get(self.ranks[0].rendezvous_address.remote())
        self.trainable = self.each("setup", addr)[0]
        for name, (seed, tenant_lora) in tenants.items():
            self.each("add_tenant", name, tenant_lora, seed)
        # seconds the last pass or step spent swapping (the slowest rank); None before the first one
        self.last_swap: float | None = None

    def each(self, method: str, *args) -> list:
        """method(*args) on every rank; the ranks' results in rank order."""
        return ray.get([getattr(w, method).remote(*args) for w in self.ranks])

    def fwd_bwd(self, tenant: str, batch, clip=None, method="forward_backward") -> dict[str, torch.Tensor]:
        """One pass of batch, sharded over the ranks; the ranks' outputs concatenated."""
        refs = [getattr(w, method).remote(tenant, part, clip) for w, part in zip(self.ranks, shard(batch, self.n), strict=True)]
        outs = ray.get(refs)
        self.last_swap = max(o["swap_seconds"] for o in outs)
        return {k: torch.cat([o[k] for o in outs]) for k in ("row_loss", "logprobs", "elementwise", "clamped")}

    def optim(self, tenant: str, params: OptimParams) -> float:
        """One optimizer step of the tenant; the grad norm, which every rank must agree on."""
        outs = self.each("optim_step", tenant, params)
        norms = [o["grad_norm"] for o in outs]
        assert len(set(norms)) == 1, f"ranks disagree on the grad norm: {norms}"
        self.last_swap = max(o["swap_seconds"] for o in outs)
        return norms[0]

    def lora(self, tenant: str) -> dict[str, torch.Tensor]:
        """The tenant's LoRA weights, gathered (fp32)."""
        return self.each("lora_state", tenant)[0]

    def optimizer_state(self, tenant: str):
        """(family, state) of the tenant's optimizer, gathered."""
        return self.each("_optimizer_state", tenant)[0]

    def kill(self) -> None:
        for w in self.ranks:
            ray.kill(w)
