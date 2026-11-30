"""A group of AutomodelWorker ranks as Ray actors, driven as the backend drives them.

Every worker op is a collective: it runs on every rank, or the group hangs. The methods here
name those ops, so a test cannot call one on rank 0 alone. Imported by the GPU tests only.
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
    Define it inside the test function: one defined at a test module's top level failed to import
    in the Ray actor process.
    """

    def __init__(self, model: str, lora: LoraSpec, config: AutomodelConfig,
                 tenants: dict[str, tuple[int, LoraSpec]], worker_cls: type[AutomodelWorker] = AutomodelWorker):
        cls = ray.remote(num_gpus=1, num_cpus=1)(worker_cls)
        self.n = config.train_gpus
        self.ranks = [cls.remote(r, model, lora, config) for r in range(self.n)]
        addr = ray.get(self.ranks[0].rendezvous_address.remote())
        self.trainable = self.each("setup", addr)[0]
        for name, (seed, tenant_lora) in tenants.items():
            self.add_tenant(name, tenant_lora, seed)
        self.last_swap = 0.0    # seconds the last pass or step spent swapping (the slowest rank)

    def each(self, method: str, *args) -> list:
        """method(*args) on every rank; the ranks' results in rank order."""
        return ray.get([getattr(w, method).remote(*args) for w in self.ranks])

    def add_tenant(self, name: str, lora: LoraSpec, seed: int) -> None:
        self.each("add_tenant", name, lora, seed)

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

    def save_state(self, tenant: str, path: str) -> None:
        self.each("save_state", tenant, path)

    def load_state(self, tenant: str, adapter: str, optimizer_dir: str | None) -> None:
        self.each("load_state", tenant, adapter, optimizer_dir)

    def export_adapter(self, tenant: str, path: str) -> None:
        self.each("export_adapter", tenant, path)

    def kill(self) -> None:
        for w in self.ranks:
            ray.kill(w)
