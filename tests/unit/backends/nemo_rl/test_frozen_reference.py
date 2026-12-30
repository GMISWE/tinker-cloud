"""Which weights answer the prompt logprobs of a pinned sampler, on a model that may load a checkpoint: the engine's,
or the frozen reference the policy workers hold (DPO's reference). Weights are a name here ("base", the checkpoint's,
"stepped"), and a prompt's logprob is the name of the weights that scored it."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.common.sampling import generation
from tinkercloud.training.backends.nemo_rl import backend as nb

from .step_stand_ins import make_rig, run, step


class Worker:
    """A policy worker with the attributes NeMo RL's Automodel worker has: its model, and the reference it copied from
    the model at create."""

    def __init__(self):
        self.model = SimpleNamespace(weights="base")
        self.reference_model_state_dict = {"weights": "base"}


@pytest.fixture
def rig(monkeypatch):
    """make_rig's model, with two workers. A load gives them the weights named like the checkpoint's directory, a step
    the weights "stepped", and a refit copies the first one's weights to the engine."""
    backend, handle, log = make_rig(monkeypatch, megatron=False)
    workers, engine = [Worker(), Worker()], SimpleNamespace(weights="base")
    handle.policy.worker_group.workers = workers
    handle.ref_logprob_accumulator = nb._RefLogprobAccumulator(flush_interval_s=0)

    def load(policy, weights_path, optimizer_path):
        for worker in workers:
            worker.model.weights = weights_path

    def finish_step(policy):
        for worker in workers:
            worker.model.weights = "stepped"
        return 1.0

    async def refit(handle):
        engine.weights = workers[0].model.weights

    async def score_on_the_engine(*args, **kwargs):
        return {"prompt_logprobs": [None, engine.weights]}

    async def score_on_the_reference(handle, prompts):
        async def reference_pass():
            weights, = {worker.reference_model_state_dict["weights"] for worker in workers}   # one model over the ranks
            return [[None, weights] for _ in prompts]

        return await handle.scheduler.submit_barrier(reference_pass)   # in turn, as the pass it stands in for

    monkeypatch.setattr(nb, "_stage_foreign_adapter", lambda path: Path(path).name)
    monkeypatch.setattr(nb, "_policy_load_checkpoint", load)
    monkeypatch.setattr(nb, "_finish_step", finish_step)
    monkeypatch.setattr(nb, "_refit", refit)
    monkeypatch.setattr(generation, "sample_over_http", score_on_the_engine)
    monkeypatch.setattr(backend, "_run_reference_logprobs", score_on_the_reference)
    return backend, handle, log


async def score(backend, handle, pin):
    """The result of `compute_logprobs` on a sampler pinned at version `pin`."""
    return await backend.sample(handle, request_id="r", prompt_tokens=[1, 2], num_samples=1,
                                sampling_params={"max_tokens": 1}, prompt_logprobs=True, pinned_version=pin)


async def scored_by(backend, handle, pin):
    return (await score(backend, handle, pin))["prompt_logprobs"][1]


def test_a_load_is_a_new_weight_version(rig, tmp_path):
    """Regression guarded: a sample of the loaded weights reported the version of the weights before the load. On the
    split layout no certificate check catches an engine left at the old version."""
    async def body(backend, handle, log):
        handle.colocated_inference = False
        await backend.load_checkpoint(handle, tmp_path / "sft")
        result = await score(backend, handle, handle.weight_version)
        assert (result["weight_version"], result["latest_weight_version"]) == (1, 1)

    run(rig, body)


def test_a_sample_in_flight_when_a_load_comes_is_answered(rig, tmp_path, monkeypatch):
    """Catches a version raised before the running samples have drained: the sample then finds the engine a version
    behind and fails on the ver(S) certificate."""
    async def body(backend, handle, log):
        release = asyncio.Event()

        async def held(*args, **kwargs):
            await release.wait()
            return {}

        async def load_waits_for_the_sample():
            while not handle.draining:
                await asyncio.sleep(0.01)

        monkeypatch.setattr(generation, "sample_over_http", held)
        sample = asyncio.create_task(score(backend, handle, handle.weight_version))
        await asyncio.sleep(0)
        load = asyncio.create_task(backend.load_checkpoint(handle, tmp_path / "sft"))
        await asyncio.wait_for(load_waits_for_the_sample(), 5)
        release.set()
        result = await asyncio.wait_for(sample, 5)
        assert (result["weight_version"], result["latest_weight_version"]) == (0, 0)
        await asyncio.wait_for(load, 5)

    run(rig, body)


async def _a_refused_load(backend, handle, root, monkeypatch):
    def refuse(policy, weights_path, optimizer_path):
        raise RuntimeError("size mismatch for lora_A.weight")

    monkeypatch.setattr(nb, "_policy_load_checkpoint", refuse)
    with pytest.raises(BackendError, match="size mismatch"):
        await backend.load_checkpoint(handle, root / "sft")
    assert handle.weight_version == 0


async def _a_load_into_a_trained_model(backend, handle, root, monkeypatch):
    await step(backend, handle)
    await backend.load_checkpoint(handle, root / "sft")


@pytest.mark.parametrize("history", [_a_refused_load, _a_load_into_a_trained_model])
def test_a_sampler_of_the_new_model_keeps_the_base_weights(rig, tmp_path, monkeypatch, history):
    """Catches a reference that is not the base model's any more, for the sampler DPO from the base model takes: one
    moved by a load that failed, or under a model that has trained."""
    async def body(backend, handle, log):
        pin = handle.weight_version
        await history(backend, handle, tmp_path, monkeypatch)
        await step(backend, handle)
        assert await scored_by(backend, handle, pin) == "base"

    run(rig, body)
