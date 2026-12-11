"""One model's training group on Ray: a placement group of {GPU:1, CPU:1} bundles on one node, one
TorchtitanWorker per bundle, and the calls that reach every rank at once (common/rank_group.py). The
backend sees the ranks only through this class, so a CPU test can stand in a fake with the same
coroutines.

Names: the placement group is `tt-<model id>`, rank r's actor `tt-<model id>-r<r>`. A model owns its
group: full weights have no part two models could share.
"""
import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import ray
import torch
from ray.util.placement_group import remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from ...models.requests import AdamParams
from ..common.rank_group import RANK_GRACE_S, all_ranks, placed_bundles
from .config import BACKEND, TorchtitanConfig

NAME_PREFIX = "tt-"


class RankGroup:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.name = f"{NAME_PREFIX}{model_id}"
        self.pg: Optional[Any] = None
        self.ranks: List[Any] = []
        self.engine_dir: Optional[str] = None   # the engines' output folder

    async def start(self, base_model: str, flavor: str, context_length: int, config: TorchtitanConfig) -> None:
        """Place the bundles, start the ranks, build the model with the base model's weights on each.
        A failure stops what was started, then re-raises."""
        # The worker needs the training env (TorchTitan); importing it here
        # keeps this module importable where that env is absent.
        from huggingface_hub import snapshot_download

        from .worker import TorchtitanWorker

        try:
            # One node is assumed: the snapshot and the engines' folder are paths of the server's
            # node, and the ranks read them on theirs.
            snapshot = await asyncio.to_thread(snapshot_download, base_model)
            self.engine_dir = tempfile.mkdtemp(prefix=self.name)
            self.pg = await placed_bundles(self.name, config.train_gpus, f"model {self.model_id}", BACKEND)
            worker = ray.remote(num_gpus=1, num_cpus=1)(TorchtitanWorker)
            self.ranks = [
                worker.options(
                    name=f"{self.name}-r{r}",
                    scheduling_strategy=PlacementGroupSchedulingStrategy(self.pg, placement_group_bundle_index=r),
                ).remote(r, config.train_gpus, snapshot, flavor, context_length, config.pass_tokens,
                         self.engine_dir)
                for r in range(config.train_gpus)
            ]
            address = await self.ranks[0].rendezvous_address.remote()
            numel = await self._all([w.setup.remote(address) for w in self.ranks])
            assert len(set(numel)) == 1, f"ranks disagree on the model's size: {numel}"
        except BaseException:
            await self.stop()
            raise

    async def forward_backward(self, microbatches: Sequence[Dict[str, torch.Tensor]], global_tokens: int) -> List[torch.Tensor]:
        """Each rank's [S] log-probabilities, in rank order. `global_tokens`: the pass's tokens over every rank."""
        return await self._all([w.forward_backward.remote(m, global_tokens) for w, m in zip(self.ranks, microbatches, strict=True)])

    async def forward(self, microbatches: Sequence[Dict[str, torch.Tensor]]) -> List[torch.Tensor]:
        return await self._all([w.forward.remote(m) for w, m in zip(self.ranks, microbatches, strict=True)])

    async def optim_step(self, params: AdamParams) -> float:
        """The gradient norm before the clip: all-reduced, so every rank reports the same one."""
        return (await self._all([w.optim_step.remote(params) for w in self.ranks]))[0]

    async def save(self, path: Path) -> None:
        await self._all([w.save.remote(str(path)) for w in self.ranks])

    async def load(self, path: Path, optimizer: bool) -> None:
        await self._all([w.load.remote(str(path), optimizer) for w in self.ranks])

    async def stop(self) -> None:
        """Kill the ranks, free the bundles, remove the engines' folder. Safe to call twice. A step
        that raises does not keep the later ones from running; what it could not release stays
        recorded, so the next call tries it again."""
        try:
            while self.ranks:
                ray.kill(self.ranks[-1], no_restart=True)
                self.ranks.pop()
        finally:
            try:
                if self.pg is not None:
                    remove_placement_group(self.pg)
                    self.pg = None
            finally:
                if self.engine_dir is not None:
                    shutil.rmtree(self.engine_dir, ignore_errors=True)
                    self.engine_dir = None

    async def _all(self, refs: Sequence[Any]) -> List[Any]:
        return await all_ranks(refs, self.name, RANK_GRACE_S)
