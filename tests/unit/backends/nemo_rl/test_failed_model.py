"""A training pass that fails on the Megatron worker fails the model: the backend records why on the
handle, kills the model's workers without asking them to clean up, removes the placement groups and
raises ModelFailed, as does every operation on the model from then on but its delete."""
import asyncio
import math
import threading

import pytest

ray = pytest.importorskip("ray")

from tinkercloud.training.backends.base import BackendError, ModelFailed  # noqa: E402
from tinkercloud.training.backends.nemo_rl import backend as nb  # noqa: E402
from tinkercloud.training.models.requests import AdamParams  # noqa: E402
from tests.datums import ce_datum  # noqa: E402

from .step_stand_ins import make_rig, run, step  # noqa: E402

RELEASE = ["policy.kill(force=True)", "engine.kill(force=True)", "cluster.inference", "cluster.train"]


def _released(log):
    """The worker-group and cluster shutdowns in `log`, in order."""
    return [call for call in log if ".kill(" in call or call.startswith("cluster.")]


def _worker_error():
    return ray.exceptions.RayTaskError("train", "Traceback ...\nRuntimeError: found Inf in local grad norm", RuntimeError())


CAUSES = {
    "a worker's error": (_worker_error, "found Inf in local grad norm"),
    "a dead worker": (lambda: ray.exceptions.RayActorError(), "RayActorError"),
    "an error before a worker ran": (lambda: ValueError("batch of 3 does not shard over 2 ranks"), "does not shard"),
    "an error with no message": (lambda: RuntimeError(), "RuntimeError"),
    "a non-finite norm returned": (lambda: math.inf, "grad norm inf"),
    "a NaN norm returned": (lambda: math.nan, "grad norm nan"),
}


@pytest.mark.parametrize("cause", CAUSES)
def test_a_failed_pass_on_megatron_fails_the_model_and_releases_its_workers(monkeypatch, cause):
    """Regressions guarded: the step failed as an ordinary request and the model kept serving on workers
    whose state machine was mid-pass; an error with an empty message broke the failure path itself
    (IndexError on its last line) and the model was not failed; a norm that is not finite came back
    from a worker that had stepped on it and was reported as a step not taken; and a graceful
    shutdown, which calls each worker first, hangs or raises on a dead one."""
    make, names = CAUSES[cause]

    async def body(backend, handle, log):
        handle.policy.outcomes = [make()]
        with pytest.raises(ModelFailed) as failed:
            await step(backend, handle)
        assert handle.failure is not None and names in handle.failure
        assert handle.failure in str(failed.value)
        assert _released(log) == RELEASE
        assert "policy.shutdown" not in log and "engine.shutdown" not in log
        assert handle.torn_down is True
        assert handle.weight_version == 0 and "refit" not in log and "engine.wake" not in log

        await backend.delete_model(handle)   # returns, and releases nothing a second time
        assert _released(log) == RELEASE

        for name, later in (("forward", lambda: backend.forward(handle, [ce_datum([1, 2, 3])], "cross_entropy")),
                            ("step", lambda: step(backend, handle))):
            with pytest.raises(ModelFailed) as refused:
                await later()
            assert handle.failure in str(refused.value), name

    run(make_rig(monkeypatch, megatron=True), body)


@pytest.mark.parametrize("cause", ["a worker's error", "a dead worker", "an error before a worker ran",
                                   "an error with no message"])
def test_the_same_errors_on_dtensor_fail_the_request_only(monkeypatch, cause):
    """Regression guarded: a failure path that does not ask which worker ran kills the workers of a
    DTensor model, whose state after a failed pass is still known good."""
    async def body(backend, handle, log):
        handle.policy.microbatch_errors = [CAUSES[cause][0]()]
        handle.policy.outcomes = [1.5]
        with pytest.raises(BackendError) as failed:
            await step(backend, handle)
        assert type(failed.value) is BackendError
        assert handle.failure is None and _released(log) == []
        with pytest.raises(BackendError) as refused:   # the aborted step's own optim_step
            await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-4))
        assert type(refused.value) is BackendError and "policy.finish_train_step" not in log
        assert (await step(backend, handle))["grad_norm"] == 1.5

    run(make_rig(monkeypatch, megatron=False), body)


def test_what_waits_behind_the_failing_step_fails_with_the_models_failure(monkeypatch):
    """Regression guarded: a pass, and a delete, that waited in the model's scheduler got the scheduler's
    closed error: the pass answered as a plain failed request, and the delete took it for a model
    already gone and ran the graceful teardown beside the release."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [_worker_error()]
        handle.policy.hold = threading.Event()
        failing = asyncio.create_task(step(backend, handle))
        assert await asyncio.to_thread(handle.policy.entered.wait, 10)
        waiting = asyncio.create_task(backend.forward(handle, [ce_datum([1, 2, 3])], "cross_entropy"))
        delete = asyncio.create_task(backend.delete_model(handle))
        while handle.scheduler.queued() < 2:
            await asyncio.sleep(0.005)
        handle.policy.hold.set()
        with pytest.raises(ModelFailed):
            await failing
        with pytest.raises(ModelFailed, match="found Inf"):
            await waiting
        await delete
        assert _released(log) == RELEASE
        assert "policy.shutdown" not in log and "policy.get_logprobs" not in log

    run(make_rig(monkeypatch, megatron=True), body)


def test_a_sample_that_waited_for_the_step_is_not_admitted_to_the_killed_engine(monkeypatch):
    """Regression guarded: a sample that waited on the training lock went on to wake, or refit, an
    engine whose workers the failure had killed."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [_worker_error()]
        handle.policy.hold = threading.Event()
        failing = asyncio.create_task(step(backend, handle))
        assert await asyncio.to_thread(handle.policy.entered.wait, 10)
        sample = asyncio.create_task(nb._ensure_generation_ready(handle))
        await asyncio.sleep(0.05)
        assert not sample.done()
        handle.policy.hold.set()
        with pytest.raises(ModelFailed):
            await failing
        with pytest.raises(ModelFailed, match="found Inf"):
            await sample
        assert "engine.wake" not in log and "refit" not in log
        assert handle.generation_state == "training_ready"

    run(make_rig(monkeypatch, megatron=True), body)


def test_a_delete_that_arrives_during_the_release_waits_for_it(monkeypatch):
    """Regression guarded: the delete started a second release beside the one the failure was running,
    and the two killed the same worker groups twice."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [_worker_error()]
        workers = handle.policy.worker_group
        workers.hold = threading.Event()
        failing = asyncio.create_task(step(backend, handle))
        assert await asyncio.to_thread(workers.entered.wait, 10)
        delete = asyncio.create_task(backend.delete_model(handle))
        await asyncio.sleep(0.05)
        assert not delete.done()
        workers.hold.set()
        await delete
        with pytest.raises(ModelFailed):
            await failing
        assert _released(log) == RELEASE

    run(make_rig(monkeypatch, megatron=True), body)


def test_a_release_that_raised_is_run_again_by_the_delete(monkeypatch):
    """Regression guarded: a release that failed at the failure marked the model released, and its
    delete then left the engine's workers up; the clusters must go even when a kill raises."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [_worker_error()]
        handle.policy.worker_group.error = RuntimeError("ray is unreachable")
        with pytest.raises(ModelFailed, match="found Inf"):
            await step(backend, handle)
        assert handle.torn_down is False
        assert _released(log) == ["policy.kill(force=True)", "cluster.inference", "cluster.train"]
        await backend.delete_model(handle)
        assert handle.torn_down is True
        assert _released(log)[3:] == RELEASE

    run(make_rig(monkeypatch, megatron=True), body)
