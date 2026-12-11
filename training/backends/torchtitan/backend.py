"""TorchTitan backend: the registered shape of roadmap #333 (GMISWE/tinker-cloud#333).

It serves no loss function, no optimizer family and no sampler kind yet, so the services
refuse a request before it reaches a method here. Each method also refuses on its own, so
a caller that skips the services is told the backend has no implementation, not handed a
wrong result. A step of the roadmap replaces one refusal with its implementation and adds
what it serves to the declarations below.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...models.requests import Datum, OptimParams
from ..base import BackendHandle, TrainingBackend, UnsupportedFeatureError

NAME = "torchtitan"


def _refused(operation: str) -> UnsupportedFeatureError:
    return UnsupportedFeatureError(
        operation, NAME, "The backend is a scaffold; the roadmap is GMISWE/tinker-cloud#333"
    )


class TorchTitanBackend(TrainingBackend[BackendHandle]):
    SUPPORTED_LOSS_FNS = frozenset()
    SUPPORTED_OPTIMIZERS = frozenset()

    async def create_model(
        self,
        model_id: str,
        request_id: str,
        base_model: str,
        num_gpus: int,
        lora_config: Optional[Dict[str, Any]] = None,
        parallelism: Optional[Dict[str, Any]] = None,
        rl_config: Optional[Dict[str, Any]] = None,
        rollout_config: Optional[Dict[str, Any]] = None,
        native_root: Optional[Path] = None,
        *,
        optimizer: str,
    ) -> BackendHandle:
        raise _refused("create_model")

    async def forward(
        self,
        handle: BackendHandle,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        raise _refused("forward")

    async def forward_backward(
        self,
        handle: BackendHandle,
        data: List[Datum],
        loss_fn: str,
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        raise _refused("forward_backward")

    async def apply_optimizer_step(self, handle: BackendHandle, optim_params: OptimParams) -> Dict[str, Any]:
        raise _refused("apply_optimizer_step")

    async def update_inference_weights(self, handle: BackendHandle) -> None:
        raise _refused("update_inference_weights")

    async def save_checkpoint(
        self,
        handle: BackendHandle,
        root: Path,
        step: Optional[int] = None,
        persist: bool = True,
    ) -> None:
        raise _refused("save_checkpoint")

    async def load_checkpoint(self, handle: BackendHandle, root: Path, optimizer: bool = False) -> None:
        raise _refused("load_checkpoint")

    async def delete_model(self, handle: BackendHandle) -> None:
        raise _refused("delete_model")

    async def get_logprobs(self, handle: BackendHandle, data: List[Datum]) -> List[Any]:
        raise _refused("get_logprobs")

    async def sample(
        self,
        handle: BackendHandle,
        request_id: str,
        prompt_tokens: List[int],
        num_samples: int,
        sampling_params: Optional[Dict[str, Any]] = None,
        prompt_logprobs: bool = False,
        pinned_version: Optional[int] = None,
        topk_sample_logprobs: int = 0,
        topk_prompt_logprobs: int = 0,
    ) -> Dict[str, Any]:
        raise _refused("sample")

    async def prepare_for_generation(self, handle: BackendHandle) -> None:
        raise _refused("prepare_for_generation")
