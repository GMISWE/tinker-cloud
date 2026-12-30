"""
Megatron-Bridge backend
ray + megatron.bridge
"""
import asyncio
import logging
from pathlib import Path
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..base import BackendError, BackendHandle, TrainingBackend, UnsupportedFeatureError
from ...models.requests import Datum, LoraConfig, OptimParams, ParallelismConfig
from ...core.loss_registry import REQUIRED_INPUTS
from ...utils.model_config import read_raw_hf_config
from ..objectives import Objective, classification_spec
from .config import MegatronBridgeConfig

logger = logging.getLogger(__name__)

# Recipe locations inside the cu13 recipe env (deploy --profile megatron_bridge).
_RECIPE_DIR = os.environ.get("EVO2_RECIPE_DIR", "/workspace/evo2_megatron")
_RECIPE_EXAMPLES = os.path.join(_RECIPE_DIR, "examples")
_TOKENIZER_PATH = os.environ.get(
    "EVO2_TOKENIZER_PATH", os.path.join(_RECIPE_DIR, "tokenizers", "nucleotide_fast_tokenizer_512")
)


@dataclass
class MegatronBridgeHandle(BackendHandle):
    """Handle for one Evo2 classifier — a reference to its GPU worker actor."""

    base_model: str = ""
    objective: str = Objective.SEQUENCE_CLASSIFICATION.value
    num_labels: int = 0
    lora_config: Optional[Dict[str, Any]] = None
    worker: Any = None                # MegatronBridgeWorker Ray actor handle
    seq_length: int = 1024
    created_at: str = ""


async def _get(ref) -> Any:
    """Await a Ray object ref without blocking the event loop."""
    import ray
    return await asyncio.to_thread(ray.get, ref)


class MegatronBridgeBackend(TrainingBackend[MegatronBridgeHandle]):
    config: MegatronBridgeConfig

    SUPPORTED_LOSS_FNS = frozenset({"cross_entropy", "classification_ce"})
    REQUIRED_LOSS_INPUTS = {**REQUIRED_INPUTS, "cross_entropy": REQUIRED_INPUTS["classification_ce"]}

    SUPPORTED_OPTIMIZERS = frozenset({"adamw"})   # no Muon on this path
    """Megatron-native classification backend (Ray-actor delegation, no gen plane)."""

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        self.overrides = overrides or {}
        self.config = MegatronBridgeConfig.from_env()
        self._converter = None

    @property
    def converter(self):
        if self._converter is None:
            from .converter import NeMo2ClassificationDataConverter
            self._converter = NeMo2ClassificationDataConverter()
        return self._converter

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
    ) -> MegatronBridgeHandle:
        """Spawn a GPU worker actor that builds the classifier + LoRA + optimizer."""
        classification = classification_spec(await asyncio.to_thread(read_raw_hf_config, base_model))
        if classification is None:
            raise BackendError(
                f"Megatron-Bridge backend only serves classification models; {base_model!r} "
                f"declares no classification head in its config.json",
                backend="megatron_bridge", operation="create_model")
        if classification.objective is Objective.TOKEN_CLASSIFICATION:
            raise BackendError(
                f"Megatron-Bridge backend only serves sequence classification; {base_model!r} "
                f"declares a token_classification head",
                backend="megatron_bridge", operation="create_model")
        objective = classification.objective.value
        num_labels = classification.num_labels
        lora = LoraConfig.model_validate(lora_config) if lora_config is not None else None
        if lora is None or lora.rank == 0:   # rank 0 is LoraConfig's "no LoRA"
            raise BackendError(
                "full fine-tuning is not served by the megatron_bridge backend: send a lora_config with a rank above 0",
                backend="megatron_bridge", operation="create_model")
        if parallelism is not None:
            parallel = ParallelismConfig.model_validate(parallelism)
            if (parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                    or parallel.num_gpus not in (None, 1)):
                raise UnsupportedFeatureError(
                    "parallelism_config", backend="megatron_bridge",
                    suggestion="each model trains in one single-GPU worker, so tensor_parallel_size and "
                               "pipeline_parallel_size must be 1 and num_gpus must be 1 or unset")

        rc = self.config   # recipe knobs: MEGATRON_BRIDGE_* (specs/025, D17)
        seq_length = rc.seq_length
        # kwargs for evo2_1b_classifier_config (built inside the actor; Path-wrapped there)
        cfg_kwargs = dict(
            base_ckpt_dir=rc.base_ckpt_dir or base_model,
            train_jsonl=rc.train_jsonl, val_jsonl=rc.val_jsonl,
            test_jsonl=rc.test_jsonl, num_classes=num_labels,
            # the recipe writes its own checkpoints under result_dir: the
            # model's private area, so nothing lands outside the checkpoint base
            result_dir=rc.result_dir or (str(native_root) if native_root else f"/data/{model_id}"),
            experiment_name=model_id, model_size=rc.model_size,
            tensor_model_parallel_size=1,   # the worker's distributed group is one process (worker.py)
            seq_length_tokens=seq_length, backbone_seq_length=seq_length,
            train_iters=rc.train_iters,
            global_batch_size=rc.global_batch_size,
            micro_batch_size=rc.micro_batch_size,
            lr=rc.lr, min_lr=rc.min_lr,
            warmup_iters=rc.warmup_iters,
            pool=rc.pool, classifier_dropout=rc.classifier_dropout,
            # LoraConfig documents alpha = rank when unset
            use_lora=True, lora_dim=lora.rank, lora_alpha=lora.alpha if lora.alpha is not None else lora.rank,
            lora_dropout=lora.dropout,
            tokenizer_path=rc.tokenizer_path or _TOKENIZER_PATH,
        )

        try:
            import ray
            if not ray.is_initialized():
                ray.init(address=os.environ.get("RAY_ADDRESS"), ignore_reinit_error=True)
            from .worker import MegatronBridgeWorker
        except Exception as e:
            raise BackendError(
                f"ray / megatron-bridge recipe not importable ({e!r}). Run under "
                f"deploy_tinkercloud.sh --profile megatron_bridge (cu13 recipe env).",
                backend="megatron_bridge", operation="create_model") from e

        # ray.remote's actor-class type is only known where ray is installed.
        worker_actor: Any = MegatronBridgeWorker
        worker = worker_actor.remote(cfg_kwargs, _RECIPE_EXAMPLES)
        try:
            await _get(worker.ready.remote())   # blocks (in a thread) until setup() done
        except BaseException:   # a failed or cancelled start still frees the actor and its GPU
            ray.kill(worker)
            raise

        handle = MegatronBridgeHandle(
            model_id=model_id, backend_type="megatron_bridge", base_model=base_model,
            objective=objective, num_labels=num_labels,
            lora_config=lora_config, worker=worker,
            seq_length=seq_length, created_at=datetime.now().isoformat())
        logger.info(
            "[%s] megatron_bridge create_model %s: base=%s num_labels=%d seq_len=%d lora_r=%s (Ray actor)",
            request_id, model_id, base_model, num_labels, seq_length, lora.rank)
        return handle

    async def forward(self, handle: MegatronBridgeHandle, data: List[Datum], loss_fn: str,
                      loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        batch = self.converter.forward_to_backend(data, {"seq_length": handle.seq_length})
        return await _get(handle.worker.forward.remote(batch))

    async def forward_backward(self, handle: MegatronBridgeHandle, data: List[Datum], loss_fn: str,
                               loss_fn_config: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        batch = self.converter.forward_backward_to_backend(
            data, loss_fn, {"seq_length": handle.seq_length, "num_labels": handle.num_labels})
        return await _get(handle.worker.forward_backward.remote(batch))

    async def apply_optimizer_step(
        self,
        handle: MegatronBridgeHandle,
        optim_params: OptimParams,
    ) -> Dict[str, Any]:
        # the worker steps at its scheduler's rate; betas/eps are fixed at creation
        learning_rate = optim_params.learning_rate
        return await _get(handle.worker.apply_optimizer_step.remote(learning_rate))

    # --- generation plane: N/A for classification ---

    async def update_inference_weights(self, handle: MegatronBridgeHandle) -> None:
        raise _no_generation("update_inference_weights")

    async def sample(self, handle: MegatronBridgeHandle, request_id: str, prompt_tokens: List[int],
                     num_samples: int, sampling_params: Optional[Dict[str, Any]] = None,
                     prompt_logprobs: bool = False,
                     pinned_version: Optional[int] = None,
                     topk_sample_logprobs: int = 0, topk_prompt_logprobs: int = 0) -> Dict[str, Any]:
        raise _no_generation("sample")

    async def get_logprobs(self, handle: MegatronBridgeHandle, data: List[Datum]) -> List[Any]:
        raise _no_generation("get_logprobs")

    async def prepare_for_generation(self, handle: MegatronBridgeHandle) -> None:
        raise _no_generation("prepare_for_generation")

    # --- checkpoint / teardown ---

    async def save_checkpoint(self, handle: MegatronBridgeHandle, root: Path,
                              step: Optional[int] = None, persist: bool = True) -> None:
        if not persist:
            return
        try:
            await _get(handle.worker.save_checkpoint.remote(str(root)))
        except Exception as e:
            raise BackendError(f"save_checkpoint failed: {e!r}",
                               backend="megatron_bridge", operation="save_checkpoint") from e

    async def load_checkpoint(self, handle: MegatronBridgeHandle, root: Path,
                              optimizer: bool = False) -> None:
        try:
            await _get(handle.worker.load_checkpoint.remote(str(root), optimizer))
        except Exception as e:
            raise BackendError(f"load_checkpoint failed: {e!r}",
                               backend="megatron_bridge", operation="load_checkpoint") from e

    async def delete_model(self, handle: MegatronBridgeHandle) -> None:
        """Kill the model's GPU actor (frees its megatron state + GPU)."""
        if handle.worker is not None:
            import ray
            ray.kill(handle.worker)
            handle.worker = None
        logger.info("megatron_bridge model %s deleted (actor killed)", handle.model_id)


def _objective(handle: MegatronBridgeHandle) -> str:
    return handle.objective


def _no_generation(operation: str) -> BackendError:
    return BackendError(
        "only valid for the language_modeling objective (no generation plane)",
        backend="megatron_bridge", operation=operation)
