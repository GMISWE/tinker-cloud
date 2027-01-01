"""Whether a model this engine holds still takes requests, and what a failed one answers.

A backend that can no longer vouch for a model's state records why on the model's handle
(`BackendHandle.failure`) and releases its workers. From then on the model can only be deleted:
a request submitted to it is refused with 410, and a request that was accepted before the failure
resolves as Tinker's `RequestFailedResponse`, which the SDK raises without submitting it again.
"""
import logging
from typing import Any, Dict, Optional

from fastapi import HTTPException
from tinkercloud_state_client import StateRefused, StateUnavailable

from ..state.records import Records

logger = logging.getLogger(__name__)


class ModelNotFound(LookupError):
    """A model or training run this engine does not hold. api.py answers it 404 at a route, and a queued
    task's failed future carries its message; both read str(), which for a KeyError would be the repr."""

    def __init__(self, model_id: str, what: str = "Model"):
        super().__init__(f"{what} {model_id} not found")


def failure_of(training_clients: Dict[str, Dict[str, Any]], model_id: str) -> Optional[str]:
    """Why `model_id` failed, as its backend recorded it; None for a model whose state is known good
    and for one this engine does not hold (not created yet, or deleted)."""
    if model_id not in training_clients:
        return None
    return training_clients[model_id]["backend_handle"].failure


def failed_response(model_id: str, failure: str) -> Dict[str, str]:
    """The `RequestFailedResponse` body of a request the failed model had accepted."""
    return {"error": f"Model {model_id} failed and can only be deleted: {failure}", "category": "server"}


async def record_corrupted(records: Records, model_id: str) -> None:
    """Mark the training run of the failed `model_id` as `corrupted`, which is how a client that reads
    the run learns of the failure."""
    try:
        await records.update_run(model_id, {"corrupted": True})
    except (StateUnavailable, StateRefused):   # the request answers with the failure whatever the record says
        logger.exception("Model %s failed, but its training run does not say so", model_id)


def refuse_failed(training_clients: Dict[str, Dict[str, Any]], model_id: str) -> None:
    """Raises 410 naming the failure when `model_id` failed. 410, not a failed future: the SDK
    raises it at the submit and sends the request once."""
    failure = failure_of(training_clients, model_id)
    if failure is not None:
        raise HTTPException(status_code=410, detail=failed_response(model_id, failure)["error"])


def serving_model(training_clients: Dict[str, Dict[str, Any]], model_id: str) -> Dict[str, Any]:
    """The registry entry of a model that takes requests: 404 for a model this engine does not
    hold, 410 for a failed one."""
    if model_id not in training_clients:
        raise ModelNotFound(model_id)
    refuse_failed(training_clients, model_id)
    return training_clients[model_id]
