"""The Ray side that training groups of one GPU per rank share: placing a group's bundles, and a
call that reaches every rank at once.

A call fails as a whole. After the first exception the other ranks get the grace to answer, so a
verdict every rank reaches (an all-reduced norm) surfaces once, as the instance the rank sent. A rank
that does not answer within the grace is stuck in a collective its failed peer left: the call raises
RanksStranded, and the group cannot be used again.
"""
import asyncio
import logging
from typing import Any, List, Sequence

import ray
from ray.exceptions import RayTaskError
from ray.util.placement_group import placement_group, placement_group_table, remove_placement_group

from ..base import BackendError

logger = logging.getLogger(__name__)

# The cluster is static: bundles not placed within this time will not be
# placed later, so the create fails instead of hanging.
PG_READY_TIMEOUT_S = 60.0
# Expected, not measured: peers reaching the same verdict (an all-reduced norm)
# answer within seconds of each other, so a rank still running after this is
# taken to wait in a collective that will not complete.
RANK_GRACE_S = 30.0


class RanksStranded(RuntimeError):
    """A rank raised while other ranks of its group were still running; those
    ranks wait in a collective that will not complete. The rank's exception is
    the cause."""


async def placed_bundles(name: str, count: int, what: str, backend: str) -> Any:
    """A placement group `name` of `count` {GPU:1, CPU:1} bundles packed on one node, once every
    bundle is placed. Raises BackendError, with the group removed, when they are not placed in time;
    `what` names the bundles' use in that message."""
    pg = placement_group([{"GPU": 1, "CPU": 1}] * count, strategy="PACK", name=name)
    try:
        ready, _ = await asyncio.to_thread(ray.wait, [pg.ready()], timeout=PG_READY_TIMEOUT_S)
        if not ready:
            raise BackendError(f"{count} free GPUs for {what} were not placed within {PG_READY_TIMEOUT_S:.0f}s",
                               backend=backend, operation="create_model")
    except BaseException:
        remove_placement_group(pg)
        raise
    return pg


async def all_ranks(refs: Sequence[Any], group: str, grace_s: float) -> List[Any]:
    """Every rank's answer in rank order, or the first rank's exception.

    The first exception is logged when it arrives, with the remote
    traceback. If every rank then answers within `grace_s`, the first
    exception in rank order is raised: a rank's own exception as itself
    (its message is what the caller reports), with the RayTaskError that
    carried it attached as the cause; an actor death as Ray reports it.
    Otherwise RanksStranded names the ranks still running."""
    futures = [asyncio.ensure_future(r) for r in refs]
    done, pending = await asyncio.wait(futures, return_when=asyncio.FIRST_EXCEPTION)
    if pending:   # a rank raised while its peers run
        first = next(r for r, f in enumerate(futures) if f in done and f.exception() is not None)
        err = futures[first].exception()
        assert err is not None
        logger.error("training group %s: rank %d raised %s; its peers get %.0fs to answer",
                     group, first, type(_unwrap(err)).__name__, grace_s, exc_info=err)
        _, pending = await asyncio.wait(pending, timeout=grace_s)
        if pending:
            stranded = [r for r, f in enumerate(futures) if f in pending]
            for f in pending:
                f.cancel()
            raise RanksStranded(
                f"training group {group}: rank {first} raised {_unwrap(err)!r}; ranks {stranded} "
                f"did not answer within {grace_s:.0f}s and wait in a collective that will not "
                f"complete") from _unwrap(err)
    for f in futures:
        err = f.exception()
        if err is not None and _unwrap(err) is not err:
            raise _unwrap(err) from err
        if err is not None:
            raise err
    return [f.result() for f in futures]


def _unwrap(err: BaseException) -> BaseException:
    """The exception a rank raised, out of the RayTaskError that carried it."""
    # Any: ray is not installed where the type check runs, so RayTaskError
    # is Unknown there and isinstance cannot narrow to it
    e: Any = err
    return e.cause if isinstance(e, RayTaskError) else err


def sweep_named(prefix: str) -> int:
    """Kill the named actors and remove the placement groups whose name starts with `prefix`: what an
    earlier server left in this namespace. Returns how many were found."""
    found = 0
    for name in ray.util.list_named_actors():
        if name.startswith(prefix):
            ray.kill(ray.get_actor(name), no_restart=True)
            found += 1
    for info in placement_group_table().values():
        if info["name"].startswith(prefix) and info["state"] != "REMOVED":
            remove_placement_group(ray.util.get_placement_group(info["name"]))
            found += 1
    return found
