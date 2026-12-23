"""
One task per model being freed.

The reaper's tick and the server's shutdown schedule frees; neither
waits on one. A model whose backend delete is stuck (a hung op holding the
group) holds only its own task: the other expired models are still freed on
schedule, and shutdown cancels the stuck free, then frees every live model at
once. A model already being freed is not freed a second time.
"""
import asyncio
import logging
from typing import Awaitable, Callable, Collection, Dict, Iterable, List, Tuple

logger = logging.getLogger(__name__)

FreeFn = Callable[[str, str], Awaitable[None]]      # (model_id, reason) -> None; never raises
Expired = Iterable[Tuple[str, List[str]]]            # (why they are reaped, the model ids)


class ModelReaper:
    def __init__(self, free: FreeFn) -> None:
        self._free = free
        self._frees: Dict[str, asyncio.Task] = {}   # model_id -> the task freeing it

    def free(self, model_id: str, reason: str) -> asyncio.Task:
        """Free `model_id` in its own task. A model whose free is in flight
        keeps that task; the new reason is dropped."""
        if self._freeing(model_id):
            return self._frees[model_id]
        task = asyncio.create_task(self._free(model_id, reason), name=f"free:{model_id}")
        self._frees[model_id] = task
        task.add_done_callback(lambda t: self._forget(model_id, t))
        return task

    def _forget(self, model_id: str, task: asyncio.Task) -> None:
        if self._frees.get(model_id) is task:
            del self._frees[model_id]

    def inflight(self) -> int:
        return sum(1 for model_id in self._frees if self._freeing(model_id))

    def _freeing(self, model_id: str) -> bool:
        task = self._frees.get(model_id)
        return task is not None and not task.done()

    def tick(self, expired: Expired, live: Collection[str]) -> int:
        """Schedule a free for every live reaped model that is not already being freed, and return
        at once. Returns, and logs per reason, how many frees it started."""
        n = 0
        for reason, model_ids in expired:
            starting = [m for m in model_ids if m in live and not self._freeing(m)]
            if starting:
                logger.warning("%s: freeing %d model(s)", reason, len(starting))
            for model_id in starting:
                self.free(model_id, reason)
            n += len(starting)
        return n

    async def run_forever(self, interval_s: float, expired: Callable[[], Awaitable[Expired]],
                          live: Callable[[], Collection[str]], then: Callable[[], Awaitable[None]]) -> None:
        """Every `interval_s`, a tick and then `then`, which queues what a later tick claims. A pass that
        raises is logged, not fatal; a tick that raises skips that pass's `then`."""
        while True:
            await asyncio.sleep(interval_s)
            try:
                self.tick(await expired(), live())
                await then()
            except Exception:  # pylint: disable=broad-except
                logger.exception("Reaper pass failed")

    async def shutdown(self, model_ids: Iterable[str], reason: str = "shutdown") -> None:
        """Cancel every free in flight, wait for them to end, then free every
        model in `model_ids` concurrently and wait for all of them. A free that
        raised, in either phase, is reported after every free has run. Cancelled
        while it waits for the new frees, it cancels them, waits for them to end
        and raises, reporting no free's error; cancelled in the first phase, it
        starts no free."""
        inflight = [self._frees[m] for m in self._frees if self._freeing(m)]
        for task in inflight:
            task.cancel()
        if inflight:
            await asyncio.wait(inflight)
        self._frees.clear()
        frees = [self.free(model_id, reason) for model_id in model_ids]
        if frees:
            try:
                await asyncio.wait(frees)   # every model gets its free, whatever the others do
            except asyncio.CancelledError:
                # the caller stopped waiting (its time limit): a free left running would reach the
                # backend after the caller tore it down
                for task in frees:
                    task.cancel()
                await asyncio.wait(frees)
                raise
        for task in inflight + frees:
            if not task.cancelled():    # the cancel was ours; anything else a free raised broke FreeFn's contract
                task.result()
