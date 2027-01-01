
"""Run one sample as a background task and record it in the SampleFutureStore."""
import asyncio
import logging
import traceback
from typing import Any, Awaitable, Callable, Dict

from . import model_state
from ..models.responses import validate_result
from ..proto.response_conv import serialize_result
from ..state.records import Records
from ..storage.sample_futures import SampleFutureStore

logger = logging.getLogger(__name__)

def start_sample_task(
    store: SampleFutureStore,
    training_clients: Dict[str, Dict[str, Any]],
    records: Records,
    request_id: str,
    operation: str,
    task_func: Callable[[], Awaitable[Dict[str, Any]]],
) -> asyncio.Task:
    async def run() -> None:
        try:
            result = validate_result(operation, await task_func())
            # SDK >= 0.25 fetches sample results only as proto; a result with no
            # proto encoding is a server bug and fails the future, not the poll.
            proto = await asyncio.to_thread(serialize_result, operation, result)
            store.complete(request_id, result, proto)
        except asyncio.CancelledError:
            store.fail(request_id, "cancelled")   # no-op when cancel() already recorded it
            raise
        except Exception as e:  # noqa: BLE001  (#192)
            logger.error("[%s] %s failed: %s\n%s", request_id, operation, e, traceback.format_exc())
            # a sample of a model that failed answers with the model's failure, whatever its own error was
            future = store.get(request_id)
            assert future is not None   # registered by the route and pending: the sweep keeps it
            model_id = future.model_id   # None: a base-model sampler's sample
            failure = None if model_id is None else model_state.failure_of(training_clients, model_id)
            if model_id is not None and failure is not None:
                await model_state.record_corrupted(records, model_id)
            store.fail(request_id, str(e),
                       None if model_id is None or failure is None else model_state.failed_response(model_id, failure))

    task = asyncio.create_task(run())
    store.attach_task(request_id, task)
    return task