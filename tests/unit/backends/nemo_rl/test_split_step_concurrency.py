"""What else runs while a nemo_rl optimizer step is open on the workers. The unit of exclusion is the pass,
not the step: a colocated sample wakes the engine between two passes, with the step's gradients kept, and
the next pass takes the workers back; a forward, a frozen-reference pass and a save run and leave the step
open; a load and a refit are refused by name. Stand-in policy and engine (step_stand_ins).
"""
import asyncio
import threading

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.models.requests import AdamParams
from tests.datums import ce_datum

from .step_stand_ins import make_rig, run

DATA = [ce_datum([1, 2, 3])]


def _optim(backend, handle):
    return backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-4))


async def _sample(handle, log):
    """A sample as the backend admits one: through the sampling slot, onto a ready engine."""
    async with nb._sampling_slot(handle):
        log.append("sample")


def _since(log, call):
    """The calls logged after the last `call`."""
    return log[len(log) - log[::-1].index(call):]


def test_a_colocated_sample_inside_the_step_wakes_the_engine_and_the_next_pass_takes_it_back(monkeypatch):
    """Regression guarded: a sample that waited for the step's optim_step, which a client that awaits the
    sample first never sends (the cookbook's stream_minibatch); a wake that refit, or aborted the step; a
    next pass or a close that ran with the engine awake and the policy offloaded."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(_sample(handle, log), 5)
        assert _since(log, "policy.train_microbatch") == ["policy.offload_after_refit", "engine.wake", "sample"]
        assert handle.step is not None and handle.in_flight_samples == 0
        await backend.forward_backward(handle, DATA, "cross_entropy")
        assert _since(log, "sample") == ["engine.sleep", "policy.prepare_for_training", "policy.train_microbatch"]
        await asyncio.wait_for(_sample(handle, log), 5)
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        assert _since(log, "sample")[:4] == ["policy.set_learning_rate(0.0001)", "engine.sleep",
                                             "policy.prepare_for_training", "policy.finish_train_step"]
        assert log.count("policy.begin_train_step") == 1 and "policy.abort_train_step" not in log
        assert log.count("refit") == 1 and log.index("refit") > log.index("policy.finish_train_step")

    run(make_rig(monkeypatch, megatron=False), body)


def test_the_next_pass_of_the_step_waits_for_a_sample_the_wake_admitted(monkeypatch):
    """Regression guarded: a wake that did not count its sample, so the step's next pass slept the engine
    under a running generation."""
    async def body(backend, handle, log):
        await backend.forward_backward(handle, DATA, "cross_entropy")
        release = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(handle):
                log.append("sample")
                await release.wait()
        in_flight = asyncio.create_task(sample())
        while "sample" not in log:
            await asyncio.sleep(0.005)
        nxt = asyncio.create_task(backend.forward_backward(handle, DATA, "cross_entropy"))
        await asyncio.sleep(0.05)
        assert not nxt.done() and log.count("engine.sleep") == 1 and log.count("policy.train_microbatch") == 1
        release.set()
        await in_flight
        await asyncio.wait_for(nxt, 5)

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_sample_behind_a_queued_optim_step_runs_after_its_refit_with_no_wake_of_its_own(monkeypatch):
    """Regression guarded: a sample that passed the optim_step queued ahead of it and woke the engine
    before the close (a pipelined client would pay a swap every step), or that ran on the engine before
    the refit."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        handle.policy.hold = threading.Event()
        await backend.forward_backward(handle, DATA, "cross_entropy")
        closing = asyncio.create_task(_optim(backend, handle))
        assert await asyncio.to_thread(handle.policy.entered.wait, 10)
        sample = asyncio.create_task(_sample(handle, log))
        await asyncio.sleep(0.05)
        assert not sample.done()
        handle.policy.hold.set()
        await closing
        await asyncio.wait_for(sample, 5)
        assert log.index("refit") < log.index("sample")
        assert "engine.wake" not in log and "policy.offload_after_refit" not in log   # the refit woke it

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_sample_cancelled_while_it_waits_for_its_wake_is_not_counted(monkeypatch):
    """Regression guarded: a cancelled sample that left its count behind: the next pass waits for it forever."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0, 1.0]
        handle.policy.hold = threading.Event()
        await backend.forward_backward(handle, DATA, "cross_entropy")
        closing = asyncio.create_task(_optim(backend, handle))
        assert await asyncio.to_thread(handle.policy.entered.wait, 10)
        sample = asyncio.create_task(_sample(handle, log))
        await asyncio.sleep(0.05)
        sample.cancel()
        handle.policy.hold.set()
        await closing
        with pytest.raises(asyncio.CancelledError):
            await sample
        assert "sample" not in log and handle.in_flight_samples == 0
        await asyncio.wait_for(backend.forward_backward(handle, DATA, "cross_entropy"), 5)

    run(make_rig(monkeypatch, megatron=False), body)


def test_on_megatron_with_lora_a_sample_inside_the_step_pauses_it(monkeypatch):
    """Regression guarded: the Megatron worker woken through its ordinary offload, which frees the step's
    gradient buffers: the step would close on the gradients of its last pass alone."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(_sample(handle, log), 5)
        assert _since(log, "policy.train_microbatch") == ["policy.pause_train_step", "engine.wake", "sample"]
        assert "policy.offload_after_refit" not in log
        await backend.forward_backward(handle, DATA, "cross_entropy")
        assert _since(log, "sample") == ["engine.sleep", "policy.prepare_for_training", "policy.train_microbatch"]
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=True), body)


def test_on_megatron_without_lora_a_sample_inside_the_step_is_refused_naming_it(monkeypatch):
    """Regression guarded: a full fine-tune's gradients, the size of the model, left on the GPU beside the
    woken engine; a refusal that woke the engine, or closed the step."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        with pytest.raises(BackendError, match="without LoRA.*optim_step"):
            await asyncio.wait_for(_sample(handle, log), 5)
        assert "engine.wake" not in log and "policy.pause_train_step" not in log and "sample" not in log
        assert handle.step is not None and handle.in_flight_samples == 0
        await _optim(backend, handle)
        await asyncio.wait_for(_sample(handle, log), 5)   # the step closed: the refit woke the engine

    run(make_rig(monkeypatch, megatron=True, lora=False), body)


@pytest.mark.parametrize("staleness_k, served", [(0, False), (1, True)])
def test_inside_the_step_an_engine_behind_the_trainer_serves_only_within_the_declared_staleness(
        monkeypatch, staleness_k, served):
    """Regression guarded: a refit inside the open step (it offloads what the step trains on); a sample
    served from weights further behind than the model's declared bound."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        handle.staleness_k = staleness_k
        handle.weight_version, handle.generation_synced_version = 1, 0
        await backend.forward_backward(handle, DATA, "cross_entropy")
        if served:
            await asyncio.wait_for(_sample(handle, log), 5)
        else:
            with pytest.raises(BackendError, match="1 version.*behind.*optim_step"):
                await asyncio.wait_for(_sample(handle, log), 5)
        assert ("engine.wake" in log) is served and "refit" not in log and handle.step is not None
        await _optim(backend, handle)

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_frozen_reference_logprob_request_runs_inside_the_step_and_leaves_it_open(monkeypatch):
    """Regression guarded: a frozen-reference pass that waited for the step's optim_step (stream_minibatch
    with a KL penalty awaits it first), or that closed, aborted or woke the step's engine."""
    pytest.importorskip("nemo_rl", reason="the reference pass builds NeMo RL's BatchedDataDict")

    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(backend._run_reference_logprobs(handle, [[1, 2, 3]]), 5)
        assert "policy.get_reference_policy_logprobs" in log
        assert handle.step is not None and "policy.abort_train_step" not in log and "engine.wake" not in log
        assert log.count("engine.sleep") == 1
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)


def test_on_the_split_layout_a_sample_returns_inside_the_step(monkeypatch):
    """Regression guarded: the wait for the open step applied to an engine on its own GPUs, which serves
    through the step."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(_sample(handle, log), 5)
        assert "policy.finish_train_step" not in log
        await _optim(backend, handle)

    run(make_rig(monkeypatch, megatron=False, colocated=False), body)


def test_a_forward_and_a_save_inside_the_step_leave_it_open(monkeypatch, tmp_path):
    """Regression guarded: a lock held from the first forward_backward to the optim_step (the forward
    waits on it forever); a forward or a save that closed, aborted or re-slept the step's engine."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(backend.forward(handle, DATA, "cross_entropy"), 5)
        await asyncio.wait_for(backend.save_checkpoint(handle, tmp_path, step=1, persist=True), 5)
        assert _since(log, "policy.get_logprobs") == ["policy.save_checkpoint", "policy.finalize_async_save"]
        assert handle.step is not None and "policy.abort_train_step" not in log
        assert log.count("engine.sleep") == 1
        await backend.forward_backward(handle, DATA, "cross_entropy")
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        assert log.count("policy.begin_train_step") == 1 and log.count("policy.finish_train_step") == 1

    run(make_rig(monkeypatch, megatron=False), body)


@pytest.mark.parametrize("operation", ["load_checkpoint", "update_inference_weights"])
def test_a_load_or_a_refit_inside_the_step_is_refused_naming_it(monkeypatch, tmp_path, operation):
    """Regression guarded: a load that replaced the weights the step's gradients were taken at, or a refit
    that offloaded the policy the step trains on; either one closing the step."""
    monkeypatch.setattr(nb, "_policy_load_checkpoint", lambda policy, w, o: policy.log.append("policy.load"))
    monkeypatch.setattr(nb, "_stage_foreign_adapter", lambda path: path)

    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, DATA, "cross_entropy")
        call = (backend.load_checkpoint(handle, tmp_path) if operation == "load_checkpoint"
                else backend.update_inference_weights(handle))
        with pytest.raises(BackendError, match="optimizer step is open"):
            await call
        assert "policy.load" not in log and "refit" not in log and "policy.offload_after_refit" not in log
        assert handle.step is not None
        await _optim(backend, handle)
        assert log.count("refit") == 1

    run(make_rig(monkeypatch, megatron=False), body)


def test_an_ephemeral_sampler_save_inside_the_step_returns(monkeypatch, tmp_path):
    """Regression guarded: the ephemeral save, which writes nothing (the engine holds the weights), refused
    with the open step or waiting for its optim_step."""
    async def body(backend, handle, log):
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(backend.save_checkpoint(handle, tmp_path, step=None, persist=False), 5)
        assert "policy.save_checkpoint" not in log and handle.step is not None

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_delete_with_the_step_open_releases_the_model(monkeypatch):
    """Regression guarded: a delete that waited for the open step's optim_step, which never comes for a
    deleted model, and so held the GPUs."""
    async def body(backend, handle, log):
        await backend.forward_backward(handle, DATA, "cross_entropy")
        await asyncio.wait_for(backend.delete_model(handle), 5)
        assert handle.step is None and handle.torn_down
        assert "cluster.train" in log and "policy.finish_train_step" not in log

    run(make_rig(monkeypatch, megatron=False), body)
