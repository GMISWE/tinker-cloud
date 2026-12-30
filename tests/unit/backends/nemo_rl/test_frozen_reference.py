"""Which weights answer the prompt logprobs of a pinned sampler, on a model that may load a checkpoint: the engine's,
or the frozen reference the policy workers hold (DPO's reference). Weights are a name here ("base", the checkpoint's,
"stepped"), and a prompt's logprob is the name of the weights that scored it."""
import asyncio
import logging
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tinkercloud.training.backends.base import BackendError, ModelFailed, SampleRequestError
from tinkercloud.training.backends.common.sampling import generation
from tinkercloud.training.backends.nemo_rl import backend as nb

from .step_stand_ins import make_rig, run, step


class Worker:
    """A policy worker with the attributes NeMo RL's Automodel worker has: its model, and the reference it copied from
    the model at create. A function sent with `__ray_call__` runs on the worker."""

    def __init__(self):
        self.model = SimpleNamespace(weights="base")
        self.lora_enabled = True
        self.reference_model_state_dict = {"weights": "base"}
        self.__ray_call__ = SimpleNamespace(remote=lambda fn: fn(self))


@pytest.fixture
def rig(monkeypatch):
    """make_rig's model, with two workers. A load gives them the weights named like the checkpoint's directory, a step
    the weights "stepped", and a refit copies the first one's weights to the engine."""
    import ray

    copy_weights_to_reference = nb._copy_weights_to_reference   # make_rig replaces it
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

    def setup_reference_model_state(model, *, lora_enabled=False):
        worker, = [w for w in workers if w.model is model]
        assert worker.reference_model_state_dict is None, "the worker holds two references while it copies"
        assert lora_enabled == worker.lora_enabled, "only a LoRA model's copy leaves out its frozen weights"
        return dict(vars(model))

    setup = ModuleType("nemo_rl.models.automodel.setup")
    setup.setup_reference_model_state = setup_reference_model_state
    monkeypatch.setitem(sys.modules, setup.__name__, setup)
    monkeypatch.setattr(ray, "get", lambda refs, timeout=None: refs)
    monkeypatch.setattr(nb, "_copy_weights_to_reference", copy_weights_to_reference)
    monkeypatch.setattr(nb, "_stage_foreign_adapter", lambda path: Path(path).name)
    monkeypatch.setattr(nb, "_policy_load_checkpoint", load)
    monkeypatch.setattr(nb, "_finish_step", finish_step)
    monkeypatch.setattr(nb, "_refit", refit)
    monkeypatch.setattr(generation, "sample_over_http", score_on_the_engine)
    monkeypatch.setattr(backend, "_run_reference_logprobs", score_on_the_reference)
    return backend, handle, log


async def score(backend, handle, pin, **topk):
    """The result of `compute_logprobs` on a sampler pinned at version `pin`."""
    return await backend.sample(handle, request_id="r", prompt_tokens=[1, 2], num_samples=1,
                                sampling_params={"max_tokens": 1}, prompt_logprobs=True, pinned_version=pin, **topk)


async def scored_by(backend, handle, pin):
    return (await score(backend, handle, pin))["prompt_logprobs"][1]


def test_a_sampler_taken_after_a_load_keeps_the_loaded_weights(rig, tmp_path):
    """Regression guarded: DPO from a checkpoint scored against the base model. The sampler was pinned at v0, and from
    the first step on v0 was the reference taken at create. The second load catches a reference taken only at the
    first, and the full fine-tune a copy that always leaves out the frozen weights, as a LoRA model's does."""
    async def body(backend, handle, log):
        for worker in handle.policy.worker_group.workers:
            worker.lora_enabled = False
        for name in ("another", "sft"):
            await backend.load_checkpoint(handle, tmp_path / name)
        pin = handle.weight_version
        assert await scored_by(backend, handle, pin) == "sft"
        await step(backend, handle)
        assert await scored_by(backend, handle, pin) == "sft"

    run(rig, body)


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


def test_a_sampler_taken_before_a_load_is_served_live_with_the_warning(rig, tmp_path, monkeypatch, caplog):
    """Regression guarded: the loaded weights answered for the ones the sampler was pinned at, and nothing said so. The
    request comes while the load runs: a reference whose version moved only once it was copied served it too."""
    async def body(backend, handle, log):
        pin, asked, gpus_to_trainer = handle.weight_version, [], nb._gpus_to_trainer

        async def ask_first(*args, **kwargs):
            asked.append(asyncio.create_task(scored_by(backend, handle, pin)))
            await asyncio.sleep(0)
            await gpus_to_trainer(*args, **kwargs)

        monkeypatch.setattr(nb, "_gpus_to_trainer", ask_first)
        with caplog.at_level(logging.WARNING):
            await backend.load_checkpoint(handle, tmp_path / "sft")
            assert await asyncio.wait_for(asked[0], 5) == "sft"

    run(rig, body)
    assert "sampler pinned at v0 but live weights at v1" in caplog.text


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


def test_a_load_takes_no_reference_for_a_model_created_without_one(rig, tmp_path):
    """Catches a copy of the weights nothing reads, and a sampler sent to the reference a debug_train_only model does
    not have: it was refused with a TypeError from the worker, not told that there is no engine."""
    async def body(backend, handle, log):
        handle.debug_train_only, engine = True, handle.policy_generation
        for worker in handle.policy.worker_group.workers:
            worker.reference_model_state_dict = None
        await backend.load_checkpoint(handle, tmp_path / "sft")
        for worker in handle.policy.worker_group.workers:
            assert worker.model.weights == "sft" and worker.reference_model_state_dict is None
        handle.policy_generation = None   # such a model has none
        with pytest.raises(BackendError, match="generation engine not initialized"):
            await score(backend, handle, 0)
        handle.policy_generation = engine   # the stand-in's teardown stops it

    run(rig, body)


def test_a_reference_that_cannot_be_taken_fails_the_model(rig, tmp_path, monkeypatch):
    """Catches a load that fails as an ordinary request after the worker dropped its reference: the model trained on,
    and DPO had the old reference's version with no weights behind it."""
    def out_of_memory(model, *, lora_enabled=False):
        raise RuntimeError("cannot pin memory")

    monkeypatch.setattr(sys.modules["nemo_rl.models.automodel.setup"], "setup_reference_model_state", out_of_memory)

    async def body(backend, handle, log):
        with pytest.raises(ModelFailed, match="frozen reference could not be taken: RuntimeError: cannot pin memory"):
            await backend.load_checkpoint(handle, tmp_path / "sft")
        with pytest.raises(ModelFailed, match="cannot pin memory"):
            await step(backend, handle)
        assert handle.torn_down

    run(rig, body)


def test_top_k_logprobs_of_a_loaded_reference_are_refused_naming_its_version(rig, tmp_path):
    """Catches the reference's answer, which has no top-k, returned to a request for them, and a refusal that calls the
    sampler v0."""
    async def body(backend, handle, log):
        await backend.load_checkpoint(handle, tmp_path / "sft")
        pin = handle.weight_version
        await step(backend, handle)
        with pytest.raises(SampleRequestError, match=re.escape(
                "top-k logprobs are not served from the frozen reference model (v1 sampler)")):
            await score(backend, handle, pin, topk_prompt_logprobs=1)

    run(rig, body)
