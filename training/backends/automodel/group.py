"""
One training group's Ray side (R1): a placement group of {GPU:1, CPU:1}
bundles, one AutomodelWorker per bundle, and the calls that reach every rank
at once. The backend sees the ranks only through this class, so a CPU test
can stand in a fake with the same nine coroutines. Every op names its tenant:
the ranks hold one adapter per tenant of the group (worker.py).

Names: the placement group is `am-<key>`, rank r's actor `am-<key>-r<r>`.
Neither is detached (they die with the server's Ray job); the names exist so
a server that starts after a crash can sweep what the job left (R5).

A call fails as a whole (common/rank_group.py, all_ranks): a refused optimizer
step (the same verdict on every rank, the norm being all-reduced) surfaces
once, as the instance the rank sent, so the backend catches NonFiniteGradNorm
by name and reports its message. After RanksStranded the group cannot be used
again.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ray
from ray.util.placement_group import placement_group_table, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from ...models.requests import OptimParams
from ..common.rank_group import RANK_GRACE_S, all_ranks, placed_bundles
# the names this module's importers read here
from ..common.rank_group import PG_READY_TIMEOUT_S as PG_READY_TIMEOUT_S
from ..common.rank_group import RanksStranded as RanksStranded
from .config import AutomodelConfig
from .converter import Batch
from .lora import LoraSpec

NAME_PREFIX = "am-"


class TrainingGroup:
    def __init__(self, key: str):
        self.key = key
        self.name = f"{NAME_PREFIX}{key}"
        self.pg: Optional[Any] = None
        self.ranks: List[Any] = []

    async def start(self, base_model: str, lora: LoraSpec, config: AutomodelConfig) -> int:
        """Place the bundles, start the ranks, build the model on each (no
        tenant yet); returns the LoRA element count of the full model. A
        failure stops what was started, then re-raises."""
        # The worker needs the training env (Automodel); importing it here
        # keeps this module importable where that env is absent.
        from .worker import AutomodelWorker

        try:
            self.pg = await placed_bundles(self.name, config.train_gpus, f"training group {self.key}", "automodel")
            worker = ray.remote(num_gpus=1, num_cpus=1)(AutomodelWorker)
            self.ranks = [
                worker.options(
                    name=f"{self.name}-r{r}",
                    scheduling_strategy=PlacementGroupSchedulingStrategy(self.pg, placement_group_bundle_index=r),
                ).remote(r, base_model, lora, config)
                for r in range(config.train_gpus)
            ]
            init_method = await self.ranks[0].rendezvous_address.remote()
            lora_numel = await self._all([w.setup.remote(init_method) for w in self.ranks])
            # DTensor.numel() is the global count, so every rank reports the same number
            assert len(set(lora_numel)) == 1, f"ranks disagree on the LoRA size: {lora_numel}"
            return lora_numel[0]
        except BaseException:
            await self.stop()
            raise

    async def add_tenant(self, tenant: str, lora: LoraSpec, seed: int) -> None:
        """Every rank initialises the tenant's adapter from `seed` and makes it live, with the tenant's dropout."""
        await self._all([w.add_tenant.remote(tenant, lora, seed) for w in self.ranks])

    async def remove_tenant(self, tenant: str) -> None:
        """Every rank drops the tenant's state; the group stays up."""
        await self._all([w.remove_tenant.remote(tenant) for w in self.ranks])

    async def forward_backward(self, tenant: str, shards: Sequence[Batch],
                               clip: Optional[Tuple[float, float]]) -> List[Dict[str, Any]]:
        """One ray.put per rank (R3); results in rank order."""
        return await self._all([w.forward_backward.remote(tenant, ray.put(s), clip) for w, s in zip(self.ranks, shards)])

    async def forward(self, tenant: str, shards: Sequence[Batch], clip: Optional[Tuple[float, float]]) -> List[Dict[str, Any]]:
        return await self._all([w.forward.remote(tenant, ray.put(s), clip) for w, s in zip(self.ranks, shards)])

    async def optim_step(self, tenant: str, params: OptimParams) -> List[Dict[str, float]]:
        return await self._all([w.optim_step.remote(tenant, params) for w in self.ranks])

    async def export_adapter(self, tenant: str, dest: Path) -> None:
        """Rank 0 writes the tenant's HF PEFT adapter at `dest`; every rank joins the gather."""
        await self._all([w.export_adapter.remote(tenant, str(dest)) for w in self.ranks])

    async def save_state(self, tenant: str, root: Path) -> None:
        """Rank 0 writes the tenant's adapter and AdamW state under `root`; every rank joins the gathers."""
        await self._all([w.save_state.remote(tenant, str(root)) for w in self.ranks])

    async def load_state(self, tenant: str, adapter_dir: Path, optimizer_dir: Optional[Path]) -> None:
        """Every rank copies its shard of the adapter and, given optimizer_dir, of the AdamW state into the tenant."""
        opt = None if optimizer_dir is None else str(optimizer_dir)
        await self._all([w.load_state.remote(tenant, str(adapter_dir), opt) for w in self.ranks])

    async def stop(self) -> None:
        """Kill the ranks and free the bundles. Safe to call twice."""
        for w in self.ranks:
            ray.kill(w, no_restart=True)
        self.ranks = []
        if self.pg is not None:
            remove_placement_group(self.pg)
            self.pg = None

    async def _all(self, refs: Sequence[Any]) -> List[Any]:
        return await all_ranks(refs, self.key, RANK_GRACE_S)


def sweep_leftovers() -> int:
    """Kill `am-` actors and remove `am-` placement groups left in this
    namespace by an earlier server (R5). Returns how many were found."""
    found = 0
    for name in ray.util.list_named_actors():
        if name.startswith(NAME_PREFIX):
            ray.kill(ray.get_actor(name), no_restart=True)
            found += 1
    for info in placement_group_table().values():
        if info["name"].startswith(NAME_PREFIX) and info["state"] != "REMOVED":
            remove_placement_group(ray.util.get_placement_group(info["name"]))
            found += 1
    return found
