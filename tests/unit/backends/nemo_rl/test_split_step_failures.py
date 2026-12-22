"""How a nemo_rl optimizer step on the split train API fails. On DTensor a forward_backward that fails in the
workers aborts the step, which the model survives; a close that raises fails the model on both workers, as
does any training failure on Megatron. Stand-in policy and engine (step_stand_ins)."""
import asyncio
import math
import threading

import pytest

from tinkercloud.training.backends.base import BackendError, ModelFailed
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.models.requests import AdamParams
from tests.datums import ce_datum

from .step_stand_ins import make_rig, run, step

DATA = [ce_datum([1, 2, 3])]
RELEASE = ["policy.kill(force=True)", "engine.kill(force=True)", "cluster.inference", "cluster.train"]


def _optim(backend, handle):
    return backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-4))


def _fb(backend, handle, data=DATA):
    return backend.forward_backward(handle, data, "cross_entropy")


def _released(log):
    return [call for call in log if ".kill(" in call or call.startswith("cluster.")]


async def _sample(handle, log):
    async with nb._sampling_slot(handle):
        log.append("sample")


def test_a_failed_forward_backward_on_dtensor_aborts_the_step_and_the_model_trains_on(monkeypatch):
    """Regression guarded: a step whose earlier gradients the abort dropped committed by its later calls
    and its optim_step, reported as a success; an engine left asleep until the refused optim_step (a sample
    sent in between never returns); the model failed for an error the DTensor worker survives."""
    async def body(backend, handle, log):
        handle.policy.microbatch_errors = [None, RuntimeError("CUDA out of memory")]
        handle.policy.outcomes = [1.0]
        await _fb(backend, handle)
        with pytest.raises(BackendError, match="CUDA out of memory") as failed:
            await _fb(backend, handle)
        assert type(failed.value) is BackendError
        assert log.count("policy.abort_train_step") == 1
        assert log[log.index("policy.abort_train_step"):][1:3] == ["policy.offload_after_refit", "engine.wake"]
        await asyncio.wait_for(_sample(handle, log), 5)
        trained = log.count("policy.train_microbatch")
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _fb(backend, handle)
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _optim(backend, handle)
        assert log.count("policy.train_microbatch") == trained
        assert "policy.finish_train_step" not in log and "refit" not in log and handle.weight_version == 0
        await _fb(backend, handle)
        assert log.count("policy.begin_train_step") == 2
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        assert handle.weight_version == 1 and handle.failure is None and _released(log) == []

    run(make_rig(monkeypatch, megatron=False), body)


def test_an_abort_that_raises_fails_the_model(monkeypatch):
    """Regression guarded: an abort that failed left the workers' step state unknown and the model trained on
    it as if the step were gone."""
    async def body(backend, handle, log):
        handle.policy.microbatch_errors = [RuntimeError("CUDA out of memory")]
        handle.policy.abort_error = RuntimeError("worker unreachable")
        with pytest.raises(ModelFailed, match="worker unreachable"):
            await _fb(backend, handle)
        assert handle.failure is not None and _released(log) == RELEASE

    run(make_rig(monkeypatch, megatron=False), body)


def _worker_error():
    return RuntimeError("found Inf in local grad norm")


FAILURES = {
    "a DTensor close that raises": (False, "finish", _worker_error, "found Inf"),
    "a Megatron close that raises": (True, "finish", _worker_error, "found Inf"),
    "a Megatron close with an inf norm": (True, "finish", lambda: math.inf, "grad norm inf"),
    "a Megatron close with a NaN norm": (True, "finish", lambda: math.nan, "grad norm nan"),
    "a Megatron forward_backward that raises": (True, "microbatch", _worker_error, "found Inf"),
}


def test_a_failed_forward_backward_is_remembered_when_the_engines_wake_raises(monkeypatch):
    """Regression guarded: the abort's wake raised before the refusal was recorded, with the step already
    dropped: the step's later calls opened a fresh step and its optim_step committed a part of the batch
    as a success."""
    async def body(backend, handle, log):
        handle.policy.microbatch_errors = [None, RuntimeError("CUDA out of memory")]
        handle.policy_generation.wake_error = RuntimeError("the wake failed")
        await _fb(backend, handle)
        with pytest.raises(BackendError, match="the wake failed"):
            await _fb(backend, handle)
        trained = log.count("policy.train_microbatch")
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _fb(backend, handle)
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _optim(backend, handle)
        assert log.count("policy.train_microbatch") == trained and log.count("policy.begin_train_step") == 1
        assert "policy.finish_train_step" not in log and handle.weight_version == 0

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_begin_that_raises_on_dtensor_aborts_what_the_other_ranks_opened(monkeypatch):
    """Regression guarded: a rank that recorded the step before another rank's begin raised kept it open,
    and every later forward_backward of the model failed at its begin ("a train step is already open");
    the client's next forward_backward of the same step opened a step of its own, and the optim_step took
    an update that lacked the failed call's rows."""
    async def body(backend, handle, log):
        handle.policy.begin_error = RuntimeError("rank 1 died")
        handle.policy.outcomes = [1.0]
        with pytest.raises(BackendError, match="rank 1 died"):
            await _fb(backend, handle)
        assert log.count("policy.abort_train_step") == 1 and handle.step is None and handle.failure is None
        with pytest.raises(BackendError, match="rank 1 died"):
            await _fb(backend, handle)
        with pytest.raises(BackendError, match="rank 1 died"):
            await _optim(backend, handle)
        assert "policy.train_microbatch" not in log and "policy.finish_train_step" not in log
        await _fb(backend, handle)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)


def test_an_optim_step_that_cannot_take_the_workers_back_on_dtensor_drops_the_step_only(monkeypatch):
    """Regression guarded: a sample woke the engine inside the step, the optim_step's engine sleep raised
    before any close ran, and the model was failed and its workers killed for a step that could be aborted."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await _fb(backend, handle)
        await asyncio.wait_for(_sample(handle, log), 5)
        handle.policy_generation.sleep_error = RuntimeError("the engine did not sleep")
        with pytest.raises(BackendError, match="the engine did not sleep") as failed:
            await _optim(backend, handle)
        assert type(failed.value) is BackendError
        assert handle.failure is None and _released(log) == [] and handle.weight_version == 0
        assert log.count("policy.abort_train_step") == 1 and "policy.finish_train_step" not in log
        await _fb(backend, handle)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_model_that_fails_with_its_engine_awake_admits_no_sample(monkeypatch):
    """Regression guarded: a sample inside the step had woken the engine; the failure killed the engine's
    workers and left it marked ready, so the next sample went to the dead engine and not to ModelFailed."""
    def refuse(policy, lr):
        raise BackendError("the schedule rewrites the lr", backend="nemo_rl", operation="apply_optimizer_step")

    async def body(backend, handle, log):
        await _fb(backend, handle)
        await asyncio.wait_for(_sample(handle, log), 5)   # wakes the engine inside the step
        monkeypatch.setattr(nb, "_set_learning_rate", refuse)
        handle.policy.abort_error = RuntimeError("the abort died")
        with pytest.raises(ModelFailed, match="the abort died"):
            await _optim(backend, handle)
        with pytest.raises(ModelFailed, match="the abort died"):
            await asyncio.wait_for(_sample(handle, log), 5)
        assert log.count("sample") == 1

    run(make_rig(monkeypatch, megatron=False), body)


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failure_that_ends_the_model_releases_it_and_resolves_a_waiting_sample(monkeypatch, failure):
    """Regression guarded: a DTensor model that trained on after a close whose commit is unknown; a Megatron
    failure answered as a plain failed request; a sample waiting behind the failing call that hung (its
    wake never ran) or woke the killed engine."""
    megatron, where, make, names = FAILURES[failure]

    async def body(backend, handle, log):
        sample = None
        if where == "finish":
            handle.policy.outcomes = [make()]
            handle.policy.hold = threading.Event()
            await _fb(backend, handle)
            failing = asyncio.create_task(_optim(backend, handle))
            assert await asyncio.to_thread(handle.policy.entered.wait, 10)
            sample = asyncio.create_task(_sample(handle, log))
            await asyncio.sleep(0.05)
            handle.policy.hold.set()
        else:
            await _fb(backend, handle)
            handle.policy.microbatch_errors = [make()]
            failing = asyncio.create_task(_fb(backend, handle))
            sample = asyncio.create_task(_sample(handle, log))   # queued behind the failing call
        with pytest.raises(ModelFailed) as failed:
            await failing
        assert names in handle.failure and handle.failure in str(failed.value)
        assert _released(log) == RELEASE
        with pytest.raises(ModelFailed, match=names.split()[0]):
            await asyncio.wait_for(sample, 5)
        assert "sample" not in log and "engine.wake" not in log and "refit" not in log
        assert handle.weight_version == 0

    run(make_rig(monkeypatch, megatron=megatron), body)


@pytest.mark.parametrize("norm", [math.inf, -math.inf, math.nan])
def test_a_dtensor_close_with_a_non_finite_norm_is_refused_and_the_model_trains_on(monkeypatch, norm):
    """Regressions guarded: the refusal came only when the result was checked, after the version
    advanced and the engine was refit with weights that had not moved (the version then names weights
    that do not exist); and a refusal that left the colocated engine asleep, where the next sample
    never returned (none in 300 s on a live server)."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [norm, 1.5]
        with pytest.raises(BackendError) as refused:
            await step(backend, handle)
        assert not isinstance(refused.value, ModelFailed) and handle.failure is None
        assert f"grad norm is {norm}" in str(refused.value) and "not taken" in str(refused.value)
        assert handle.weight_version == 0 and handle.generation_synced_version == 0
        assert "refit" not in log
        # the step put the engine to sleep; it wakes after the training pass, with the weights it holds
        assert [call for call in log if call.startswith("engine.")] == ["engine.sleep", "engine.wake"]
        assert log.index("policy.finish_train_step") < log.index("engine.wake")
        assert handle.generation_state == "generation_ready"
        assert handle.training_resident is False   # the wake offloaded the policy: the next step prepares it

        result = await step(backend, handle)
        assert result["grad_norm"] == 1.5
        assert handle.weight_version == 1
        assert log.count("refit") == 1
        assert log.count("policy.prepare_for_training") == 2

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_step_with_no_valid_token_is_refused_before_the_close(monkeypatch):
    """Regression guarded: the step's close, which raises on a step with no valid token, reached: a raising
    close fails the model, for a batch the client sent with every weight 0."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await _fb(backend, handle, [ce_datum([1, 2, 3], weights=[0.0, 0.0, 0.0])])
        with pytest.raises(BackendError, match="no valid token") as refused:
            await _optim(backend, handle)
        assert type(refused.value) is BackendError
        assert "policy.finish_train_step" not in log and log.count("policy.abort_train_step") == 1
        assert "engine.wake" in log and handle.step is None and handle.failure is None
        await _fb(backend, handle)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_step_whose_weights_sum_to_zero_or_less_trains(monkeypatch):
    """Regression guarded: the valid-token count taken as the sum of the weights. A custom loss sends signed
    weights (-dC/dlogprob); a step whose weights summed to zero or less was refused as "no valid token"."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0, 1.0]
        await _fb(backend, handle, [ce_datum([1, 2, 3], weights=[0.5, -0.7, 0.0])])
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        await _fb(backend, handle, [ce_datum([1, 2, 3], weights=[1.0, -1.0, 0.0])])
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        assert "policy.abort_train_step" not in log and handle.weight_version == 2

    run(make_rig(monkeypatch, megatron=False), body)


@pytest.mark.parametrize("megatron", [False, True])
def test_a_first_forward_backward_that_cannot_take_the_workers_is_remembered(monkeypatch, megatron):
    """Regression guarded: a step's first forward_backward failed while the policy came back to the GPUs,
    before the begin, and no refusal was recorded: the step's next forward_backward opened a step of its
    own and the optim_step took an update that lacked the failed call's rows. On Megatron also: the model
    failed for it, with no step open on its workers."""
    async def body(backend, handle, log):
        handle.policy.prepare_error = RuntimeError("CUDA out of memory")
        handle.policy.outcomes = [1.0]
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _fb(backend, handle)
        assert handle.step is None and handle.failure is None
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _fb(backend, handle)
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _optim(backend, handle)
        assert "policy.train_microbatch" not in log and "policy.finish_train_step" not in log
        await _fb(backend, handle)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=megatron), body)


@pytest.mark.parametrize("megatron", [False, True])
def test_a_wake_inside_a_step_that_raises_leaves_the_policy_marked_offloaded(monkeypatch, megatron):
    """Regression guarded: the policy marked resident after a wake that offloaded it and then raised. The
    step's next pass skipped prepare_for_training: the Megatron worker refuses a pass on a paused step
    (the model fails), and the DTensor worker runs it on a model on the CPU."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await _fb(backend, handle)
        prepared = log.count("policy.prepare_for_training")
        handle.policy_generation.wake_error = RuntimeError("the wake failed")
        with pytest.raises(RuntimeError, match="the wake failed"):
            await asyncio.wait_for(_sample(handle, log), 5)
        await _fb(backend, handle)
        assert log.count("policy.prepare_for_training") == prepared + 1
        assert (await _optim(backend, handle))["grad_norm"] == 1.0 and handle.failure is None

    run(make_rig(monkeypatch, megatron=megatron), body)


def test_a_load_clears_the_refusal_of_a_failed_step(monkeypatch, tmp_path):
    """Regression guarded: the refusal a failed forward_backward recorded outliving a load of other weights:
    every forward_backward after the load was refused for a step that trained on the replaced weights."""
    monkeypatch.setattr(nb, "_policy_load_checkpoint", lambda policy, w, o: policy.log.append("policy.load"))
    monkeypatch.setattr(nb, "_stage_foreign_adapter", lambda path: path)

    async def body(backend, handle, log):
        handle.policy.microbatch_errors = [RuntimeError("CUDA out of memory")]
        handle.policy.outcomes = [1.0]
        with pytest.raises(BackendError, match="CUDA out of memory"):
            await _fb(backend, handle)
        await backend.load_checkpoint(handle, tmp_path)
        await _fb(backend, handle)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)
