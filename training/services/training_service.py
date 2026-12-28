"""
Training Service - Business Logic for Training Operations

Thin orchestration layer that delegates to the TrainingBackend abstraction.
All backend-specific logic (data conversion, validation, actor calls) lives
in the concrete backend implementation (e.g. MilesBackend, NemoRLBackend).
"""
import logging
from typing import Dict, List, Any, Optional

from ..backends.base import TrainingBackend, UnsupportedFeatureError, wire_shape
from ..models.requests import OptimParams, target_not_in_input

logger = logging.getLogger(__name__)


class TrainingService:
    """
    Handles training operations: forward, forward_backward, optimizer step.

    Delegates all backend-specific work to the injected TrainingBackend.
    """

    def __init__(self, backend: TrainingBackend):
        self.backend = backend

    def _check_loss_supported(self, loss_fn: str) -> None:
        supported = self.backend.SUPPORTED_LOSS_FNS
        if loss_fn not in supported:
            raise UnsupportedFeatureError(
                f"loss_fn {loss_fn!r}", backend=type(self.backend).__name__,
                suggestion=f"this backend supports: {', '.join(sorted(supported))}",
            )

    def check_target_rank(self, data: List[Any], loss_fn: str) -> None:
        """Raises UnsupportedFeatureError for `target_tokens` above rank 1 under a loss
        the backend reads one target per position for. The router calls it before it
        queues the pass. Which shapes a declared loss reads is the backend's converter's."""
        if loss_fn in self.backend.NK_TARGET_LOSS_FNS:
            return
        for i, datum in enumerate(data):
            target = datum.loss_fn_inputs.get("target_tokens")   # RL datums may carry none
            if target is None:
                continue
            shape = wire_shape(target)
            if len(shape) > 1:
                served = ", ".join(sorted(self.backend.NK_TARGET_LOSS_FNS)) or "no loss function"   # message text for an empty declaration
                raise UnsupportedFeatureError(
                    f"target_tokens of rank {len(shape)} (datum {i}, shape {shape}) under {loss_fn}",
                    backend=type(self.backend).__name__,
                    suggestion=f"this backend reads [N, K] target_tokens under: {served}",
                )

    def check_targets_follow_input(self, data: List[Any], loss_fn: str) -> None:
        """Raises UnsupportedFeatureError for a rank-1 `target_tokens` that a TARGETS_FROM_INPUT backend would replace
        with model_input's next token. The router calls it before it queues the pass."""
        if not self.backend.TARGETS_FROM_INPUT:
            return
        weighed_by = "weights" if loss_fn == "cross_entropy" else "advantages"
        for i, datum in enumerate(data):
            target = datum.loss_fn_inputs.get("target_tokens")   # RL datums may carry none
            if target is None or len(wire_shape(target)) > 1:   # [N, K]: the loss reads the targets sent
                continue
            differing = target_not_in_input(datum, weighed_by)
            if differing is None:
                continue
            position, sent, following = differing
            way_out = ("" if loss_fn not in self.backend.NK_TARGET_LOSS_FNS else
                       ", or send every datum's target_tokens and weights in shape [N, 1] to train them as sent")
            raise UnsupportedFeatureError(
                f"target_tokens[{position}] of datum {i} is {sent} where model_input goes on with {following}",
                backend=type(self.backend).__name__,
                suggestion=f"this backend trains and scores the input's next token: set {weighed_by} to 0 there{way_out}",
            )

    async def forward(
        self,
        model_id: str,
        data: List[Any],
        loss_fn: str,
        client_info: Dict[str, Any],
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Execute forward-only pass (no gradients).

        Used for DPO reference model inference — computes logprobs without
        computing gradients.
        """
        logger.info("Forward pass for %s", model_id)
        self._check_loss_supported(loss_fn)

        handle = client_info["backend_handle"]
        result = await self.backend.forward(handle, data, loss_fn, loss_fn_config=loss_fn_config)

        logger.info("Forward pass completed for %s", model_id)
        return result

    async def forward_backward(
        self,
        model_id: str,
        data: List[Any],
        loss_fn: str,
        client_info: Dict[str, Any],
        loss_fn_config: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Execute forward-backward pass (accumulate gradients, no optimizer step).
        """
        logger.info("Forward-backward pass for %s", model_id)
        self._check_loss_supported(loss_fn)

        handle = client_info["backend_handle"]
        result = await self.backend.forward_backward(handle, data, loss_fn, loss_fn_config=loss_fn_config)

        logger.info("Forward-backward completed for %s", model_id)
        return result

    @staticmethod
    def require_optimizer_family(client_info: Dict[str, Any], optim_params: OptimParams) -> None:
        """Raises ValueError (a 400) naming both families when the step's
        parameters are not the model's family."""
        family = client_info["optimizer_config"]["type"]
        if optim_params.type != family:
            raise ValueError(f"optim_step carries {optim_params.type} parameters but the model's optimizer is {family}")

    async def apply_optimizer_step(
        self,
        model_id: str,
        client_info: Dict[str, Any],
        optim_params: OptimParams,
    ) -> Dict[str, Any]:
        """
        Apply optimizer step to update model weights. `optim_params` passed
        `require_optimizer_family`.
        """
        logger.info("Optimizer step for %s", model_id)

        handle = client_info["backend_handle"]
        logger.info("Setting learning rate to %s for %s", optim_params.learning_rate, model_id)

        result = await self.backend.apply_optimizer_step(handle, optim_params)

        # Mirror top-level grad_norm into the metrics dict: the SDK's
        # OptimStepResponse carries only `metrics` (upstream shape), so a
        # value left at top level is silently dropped at the client seam.
        if result.get("grad_norm") is not None:
            metrics = dict(result.get("metrics") or {})
            metrics.setdefault("grad_norm", float(result["grad_norm"]))
            result["metrics"] = metrics

        logger.info(
            "Optimizer step completed for %s: grad_norm=%s, success=%s",
            model_id,
            result.get("grad_norm", "N/A"),
            result.get("success", "N/A"),
        )
        return result
