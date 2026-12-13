"""TorchtitanBackend over stand-in ranks: what a create refuses and releases, what a request is
refused for, how requests share passes, what reaches the ranks, and the fault path."""
import asyncio
import sys
import types
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.datums import ce_datum
from tinkercloud.training.backends.base import BackendError, ModelFailed, UnsupportedFeatureError
from tinkercloud.training.backends.torchtitan import backend as mod
from tinkercloud.training.backends.torchtitan import group as group_mod
from tinkercloud.training.backends.torchtitan.backend import FLAVORS, TorchtitanBackend
from tinkercloud.training.backends.torchtitan.config import TorchtitanConfig
from tinkercloud.training.models.requests import AdamParams

MODEL = "Qwen/Qwen3-0.6B-Base"
CONFIG = dict(train_gpus=2, pass_tokens=8)
run = asyncio.run


class Ranks:
    """RankGroup stand-in: a position's log-probability is minus its token id; optim_step reports
    the learning rate as the norm; any call raises `fault` once when one is set."""
    made = []

    def __init__(self, model_id):
        self.model_id = model_id
        self.started = None
        self.passes = []     # (kind, each rank's input)
        self.steps = []
        self.saves = []
        self.loads = []
        self.fault = None
        self.hold = None     # asyncio.Event a pass waits for
        self.stopped = False
        Ranks.made.append(self)

    def _maybe_fault(self):
        if self.fault is not None:
            fault, self.fault = self.fault, None
            raise fault

    async def start(self, base_model, flavor, context_length, config):
        self.started = (base_model, flavor, context_length, config)

    async def forward_backward(self, microbatches, global_tokens):
        return self._run("forward_backward", microbatches)

    async def forward(self, microbatches):
        if self.hold is not None:
            await self.hold.wait()
        return self._run("forward", microbatches)

    def _run(self, kind, microbatches):
        self._maybe_fault()
        self.passes.append((kind, [m["input"].tolist() for m in microbatches]))
        return [-m["input"].float() for m in microbatches]

    async def optim_step(self, params):
        self._maybe_fault()
        self.steps.append(params)
        return params.learning_rate

    async def save(self, path):
        self._maybe_fault()
        self.saves.append(path)

    async def load(self, path, optimizer):
        self.loads.append((path, optimizer))

    async def stop(self):
        self.stopped = True


@pytest.fixture
def backend(monkeypatch):
    Ranks.made = []
    monkeypatch.setattr(mod, "RankGroup", Ranks)
    monkeypatch.setattr(mod, "sweep_named", lambda prefix: 0)
    monkeypatch.setattr(mod, "read_raw_hf_config", lambda base_model: {"model_type": "qwen3", "max_position_embeddings": 12, "vocab_size": 100})
    return TorchtitanBackend(overrides=CONFIG)


async def model(backend, **kwargs):
    handle = await backend.create_model("m", "req", MODEL, 2, optimizer="adamw", **kwargs)
    return handle, handle.ranks


def logprobs(result):
    return [o["logprobs"]["data"] for o in result["loss_fn_outputs"]]


async def queued_together(backend, handle, ranks, *requests):
    """Each request's forward_backward result, all of them queued while a forward holds the ranks:
    what the scheduler coalesces is then the same in every run."""
    ranks.hold = asyncio.Event()
    blocker = asyncio.ensure_future(backend.forward(handle, [ce_datum([9])], "cross_entropy"))
    calls = [asyncio.ensure_future(backend.forward_backward(handle, data, "cross_entropy")) for data in requests]
    await until(lambda: handle.scheduler.queued() == len(requests), tries=2000, pause=0.001)
    ranks.hold.set()
    await blocker
    del ranks.passes[0]
    return await asyncio.gather(*calls)


async def until(condition, tries=100, pause=0.0):
    for _ in range(tries):
        if condition():
            return
        await asyncio.sleep(pause)
    raise AssertionError("the condition never held")


# --- create -------------------------------------------------------------------------------------

def test_create_starts_the_ranks_with_the_models_flavor_and_context(backend):
    """Catches a create that builds another architecture than the base model's, or a context
    length that is not the model's own."""
    async def go():
        handle, ranks = await model(backend, lora_config={"rank": 0})
        assert ranks.started == (MODEL, FLAVORS[MODEL], 12, backend.config)
        assert handle.context_length == 12 and handle.hf_path == MODEL and handle.backend_type == "torchtitan"
        await backend.delete_model(handle)
        assert ranks.stopped
    run(go())


def test_create_refuses_a_lora_rank_above_zero(backend):
    """Catches rank 8 silently trained as full weights."""
    with pytest.raises(BackendError, match="LoRA is not served") as error:
        run(model(backend, lora_config={"rank": 8}))
    assert not isinstance(error.value, UnsupportedFeatureError) and Ranks.made == []


def test_create_refuses_a_model_outside_the_table_and_names_the_served(backend):
    async def go():
        await backend.create_model("m", "req", "meta-llama/Llama-3.1-8B", 2, optimizer="adamw")
    with pytest.raises(BackendError, match="'meta-llama/Llama-3.1-8B' is not served") as error:
        run(go())
    assert all(name in str(error.value) for name in FLAVORS) and Ranks.made == []


def test_create_refuses_a_parallelism_config_and_names_the_setting(backend):
    """Catches a client's rank count dropped without a word."""
    with pytest.raises(UnsupportedFeatureError, match="TORCHTITAN_TRAIN_GPUS"):
        run(model(backend, parallelism={"num_gpus": 4}))
    assert Ranks.made == []


def test_create_refuses_a_classification_head(backend, monkeypatch):
    monkeypatch.setattr(mod, "read_raw_hf_config", lambda base_model: {
        "architectures": ["Qwen3ForSequenceClassification"], "num_labels": 3, "max_position_embeddings": 12, "vocab_size": 100})
    with pytest.raises(BackendError, match="language-modeling only"):
        run(model(backend))
    assert Ranks.made == []


def test_create_stops_every_started_rank_when_one_fails_setup(monkeypatch, tmp_path):
    """Catches actors, bundles and the engines' folder left behind by a failed create: they would
    hold the GPUs until the server exits."""
    killed, removed = [], []

    class Call:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *args):
            return self.fn(*args)

    class Actor:
        def __init__(self, rank):
            self.rank = rank
            self.rendezvous_address = Call(self._address)
            self.setup = Call(self._setup)

        async def _address(self):
            return ("host", 1)

        async def _setup(self, address):
            if self.rank == 1:
                raise RuntimeError("out of memory while loading the weights")
            return 7

    class ActorClass:
        def options(self, **options):
            return self

        def remote(self, rank, *args):
            return Actor(rank)

    async def placed(name, count, what, backend):
        return "pg"

    monkeypatch.setattr(group_mod, "ray", types.SimpleNamespace(
        remote=lambda **resources: lambda cls: ActorClass(), kill=lambda actor, no_restart: killed.append(actor.rank)))
    monkeypatch.setattr(group_mod, "placed_bundles", placed)
    monkeypatch.setattr(group_mod, "remove_placement_group", removed.append)
    monkeypatch.setattr(mod, "sweep_named", lambda prefix: 0)
    monkeypatch.setattr(group_mod, "PlacementGroupSchedulingStrategy", lambda pg, placement_group_bundle_index: None)
    monkeypatch.setattr(group_mod.tempfile, "mkdtemp", lambda prefix: str(Path(tmp_path, "engines").mkdir() or tmp_path / "engines"))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda base_model: "/snapshot")
    monkeypatch.setitem(sys.modules, group_mod.__name__.rsplit(".", 1)[0] + ".worker",
                        types.SimpleNamespace(TorchtitanWorker=object))
    monkeypatch.setattr(mod, "read_raw_hf_config", lambda base_model: {"max_position_embeddings": 12, "vocab_size": 100})

    backend = TorchtitanBackend(overrides=CONFIG)
    with pytest.raises(RuntimeError, match="out of memory"):
        run(model(backend))
    assert sorted(killed) == [0, 1] and removed == ["pg"] and not (tmp_path / "engines").exists()


# --- requests -----------------------------------------------------------------------------------

def test_a_datum_longer_than_the_context_is_refused_with_both_numbers(backend):
    async def go():
        handle, ranks = await model(backend)
        with pytest.raises(BackendError, match=r"13 tokens is longer than the model's context of 12"):
            await backend.forward(handle, [ce_datum([1] * 13)], "cross_entropy")
        assert ranks.passes == []
    run(go())


def test_a_request_above_the_pass_limit_on_a_rank_is_refused_by_name(backend):
    """Catches a pass longer than the engine was built for reaching the ranks."""
    async def go():
        handle, ranks = await model(backend)
        with pytest.raises(BackendError, match=r"9 tokens on one rank, above the server's TORCHTITAN_PASS_TOKENS 8"):
            await backend.forward_backward(handle, [ce_datum([1] * 9), ce_datum([2])], "cross_entropy")
        fits = await backend.forward_backward(handle, [ce_datum([1] * 8), ce_datum([2] * 8)], "cross_entropy")
        assert [len(lp) for lp in logprobs(fits)] == [8, 8] and len(ranks.passes) == 1
    run(go())


def test_queued_requests_above_the_limit_together_run_as_two_passes(backend):
    """Catches coalescing past the limit, and a request answered with another's log-probabilities."""
    async def go():
        handle, ranks = await model(backend)
        a, b = await queued_together(backend, handle, ranks, [ce_datum([1] * 6), ce_datum([2] * 6)],
                                     [ce_datum([3] * 5), ce_datum([4] * 2)])
        assert [inputs for _, inputs in ranks.passes] == [[[1] * 6, [2] * 6], [[3] * 5, [4, 4, 0, 0, 0]]]
        assert logprobs(a) == [[-1.0] * 6, [-2.0] * 6] and logprobs(b) == [[-3.0] * 5, [-4.0] * 2]
        assert a["loss"] == 18.0 and b["loss"] == 23.0
    run(go())


def test_queued_requests_within_the_limit_share_a_pass(backend):
    """Catches a coalesced pass that mixes up whose data is whose."""
    async def go():
        handle, ranks = await model(backend)
        a, b = await queued_together(backend, handle, ranks, [ce_datum([1] * 3), ce_datum([2] * 2)], [ce_datum([3] * 4)])
        assert [inputs for _, inputs in ranks.passes] == [[[1, 1, 1, 3, 3, 3, 3], [2, 2, 0, 0, 0, 0, 0]]]
        assert logprobs(a) == [[-1.0] * 3, [-2.0] * 2] and logprobs(b) == [[-3.0] * 4]
    run(go())


def test_a_forward_and_a_forward_backward_do_not_share_a_pass(backend):
    async def go():
        handle, ranks = await model(backend)
        await asyncio.gather(backend.forward(handle, [ce_datum([1])], "cross_entropy"),
                             backend.forward_backward(handle, [ce_datum([2])], "cross_entropy"))
        assert [kind for kind, _ in ranks.passes] == ["forward", "forward_backward"]
        assert await backend.get_logprobs(handle, [ce_datum([5, 6])]) == [[-5.0, -6.0]]
    run(go())


def test_the_optimizer_steps_values_reach_the_ranks_as_sent(backend):
    """Catches a step taken with the engine's own learning rate, betas or clip."""
    async def go():
        handle, ranks = await model(backend)
        params = AdamParams(learning_rate=3e-5, beta1=0.8, beta2=0.7, eps=1e-6, weight_decay=0.01, grad_clip_norm=2.5)
        await backend.forward_backward(handle, [ce_datum([1])], "cross_entropy")
        out = await backend.apply_optimizer_step(handle, params)
        assert ranks.steps == [params]
        assert out == {"grad_norm": 3e-5, "weight_version": 1, "metrics": {}} and handle.weight_version == 1
    run(go())


def test_a_save_writes_under_the_backends_directory_and_a_load_passes_the_flag(backend, tmp_path):
    """Catches a weights-only load that also restores the optimizer state."""
    async def go():
        handle, ranks = await model(backend)
        await backend.save_checkpoint(handle, tmp_path, step=1)
        await backend.save_checkpoint(handle, tmp_path / "sampler", step=None, persist=False)
        assert ranks.saves == [tmp_path / "torchtitan"]
        await backend.load_checkpoint(handle, tmp_path)
        await backend.load_checkpoint(handle, tmp_path, optimizer=True)
        assert ranks.loads == [(tmp_path / "torchtitan", False), (tmp_path / "torchtitan", True)]
        assert handle.weight_version == 2
    run(go())


def test_a_load_refuses_a_root_without_the_directory_by_name(backend, tmp_path):
    async def go():
        handle, ranks = await model(backend)
        with pytest.raises(BackendError, match=r"holds no torchtitan/ directory"):
            await backend.load_checkpoint(handle, tmp_path, optimizer=True)
        assert ranks.loads == []
    run(go())


@pytest.mark.parametrize("operation", ("forward_backward", "apply_optimizer_step"))
def test_a_rank_fault_fails_the_model_and_releases_the_ranks(backend, operation):
    """Catches a model left looking healthy after a rank died: its later requests would queue
    behind ranks stuck in a collective."""
    async def call(handle):
        if operation == "forward_backward":
            return await backend.forward_backward(handle, [ce_datum([1])], "cross_entropy")
        return await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-4))

    async def go():
        handle, ranks = await model(backend)
        await backend.forward_backward(handle, [ce_datum([1])], "cross_entropy")
        ranks.fault = RuntimeError("CUDA out of memory")
        with pytest.raises(ModelFailed, match=f"{operation} failed on a rank.*CUDA out of memory"):
            await call(handle)
        assert handle.failure is not None and "CUDA out of memory" in handle.failure
        await until(lambda: ranks.stopped)
        with pytest.raises(ModelFailed, match="CUDA out of memory"):
            await backend.forward(handle, [ce_datum([1])], "cross_entropy")
        assert len(ranks.passes) == 1
        await backend.delete_model(handle)   # a failed model can still be deleted
    run(go())


def test_a_step_with_no_gradient_kept_is_refused_and_the_model_lives(backend):
    """Catches a client's stray optimizer step (its forward_backward was refused) costing the model:
    on the ranks the step is a fault."""
    async def go():
        handle, ranks = await model(backend)
        step = AdamParams(learning_rate=1e-4)
        for _ in range(2):   # before any forward_backward, and right after a step
            with pytest.raises(BackendError, match="no gradients to step") as error:
                await backend.apply_optimizer_step(handle, step)
            assert not isinstance(error.value, ModelFailed) and handle.failure is None
            await backend.forward(handle, [ce_datum([1])], "cross_entropy")   # a forward keeps no gradient
            with pytest.raises(BackendError, match="no gradients to step"):
                await backend.apply_optimizer_step(handle, step)
            await backend.forward_backward(handle, [ce_datum([1])], "cross_entropy")
            await backend.apply_optimizer_step(handle, step)
        assert len(ranks.steps) == 2
    run(go())


def test_a_token_outside_the_vocabulary_is_refused_before_the_ranks(backend):
    async def go():
        handle, ranks = await model(backend)
        with pytest.raises(BackendError, match="outside the model's vocabulary of 100"):
            await backend.forward_backward(handle, [ce_datum([1, 100])], "cross_entropy")
        assert ranks.passes == [] and handle.failure is None
    run(go())


def test_a_load_refuses_another_models_checkpoint_before_the_ranks(backend, tmp_path):
    """Catches a checkpoint of another architecture failing on the ranks, which costs the model."""
    async def go():
        handle, ranks = await model(backend)
        (tmp_path / "torchtitan").mkdir()
        with pytest.raises(BackendError, match="no readable torchtitan/base_model.json"):
            await backend.load_checkpoint(handle, tmp_path)
        (tmp_path / "torchtitan" / "base_model.json").write_text('{"base_model": "Qwen/Qwen3-1.7B"}')
        with pytest.raises(BackendError, match="saved from 'Qwen/Qwen3-1.7B', and this model is 'Qwen/Qwen3-0.6B-Base'"):
            await backend.load_checkpoint(handle, tmp_path, optimizer=True)
        assert ranks.loads == [] and handle.failure is None
    run(go())


def test_a_failed_stop_still_frees_the_bundles_and_keeps_what_is_left(monkeypatch, tmp_path):
    """Catches a kill that raises leaving the placement group, and so the GPUs, held."""
    removed = []

    def kill(actor, no_restart):
        if actor == "r0":
            raise RuntimeError("the Ray connection dropped")

    monkeypatch.setattr(group_mod, "ray", types.SimpleNamespace(kill=kill))
    monkeypatch.setattr(group_mod, "remove_placement_group", removed.append)
    group = group_mod.RankGroup("m")
    group.ranks, group.pg, group.engine_dir = ["r0", "r1"], "pg", str(tmp_path / "engines")
    (tmp_path / "engines").mkdir()
    with pytest.raises(RuntimeError, match="connection dropped"):
        run(group.stop())
    assert group.ranks == ["r0"] and removed == ["pg"] and group.pg is None and not (tmp_path / "engines").exists()


def test_a_delete_cancelled_while_a_pass_runs_still_stops_the_ranks(backend):
    """Catches a cancelled delete that leaves the model's GPUs held."""
    async def body():
        handle, ranks = await model(backend)
        ranks.hold = asyncio.Event()
        running = asyncio.ensure_future(backend.forward(handle, [ce_datum([9])], "cross_entropy"))
        await until(lambda: handle.scheduler.queued() == 0 and not running.done())
        deleting = asyncio.ensure_future(backend.delete_model(handle))
        await asyncio.sleep(0)
        deleting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await deleting
        await until(lambda: ranks.stopped)
        assert ranks.stopped
        ranks.hold.set()
        await asyncio.gather(running, return_exceptions=True)
    run(body())


def test_a_second_save_that_fails_leaves_no_file_that_says_it_completed(backend, tmp_path):
    """Catches a load that accepts a directory a failed save half rewrote, by the first save's marker."""
    async def body():
        handle, ranks = await model(backend)
        await backend.save_checkpoint(handle, tmp_path, step=1)
        assert (tmp_path / "torchtitan" / "base_model.json").exists()
        ranks.fault = RuntimeError("the disk filled")
        with pytest.raises(ModelFailed):
            await backend.save_checkpoint(handle, tmp_path, step=2)
        assert not (tmp_path / "torchtitan" / "base_model.json").exists()
    run(body())


def test_a_save_to_a_root_that_cannot_be_written_is_refused_and_the_model_lives(backend, tmp_path):
    """Catches a save path the request got wrong costing the model its weights."""
    async def body():
        handle, ranks = await model(backend)
        (tmp_path / "file").write_text("")
        with pytest.raises(BackendError, match="could not write torchtitan/") as refused:
            await backend.save_checkpoint(handle, tmp_path / "file", step=1)
        assert not isinstance(refused.value, ModelFailed) and handle.failure is None and ranks.saves == []
        await backend.save_checkpoint(handle, tmp_path, step=1)
    run(body())


def test_the_first_create_sweeps_what_an_earlier_server_left(backend, monkeypatch):
    """Catches a restarted server whose creates wait on GPUs its predecessor's groups still hold."""
    swept = []
    monkeypatch.setattr(mod, "sweep_named", lambda prefix: swept.append(prefix) or 0)

    async def body():
        await backend.create_model("a", "req", MODEL, 2, optimizer="adamw")
        await backend.create_model("b", "req", MODEL, 2, optimizer="adamw")
    run(body())
    assert swept == [group_mod.NAME_PREFIX]


def test_no_sampler_kind_is_served():
    """Catches a sampler save answered with a session the model can never sample from."""
    assert TorchtitanBackend.SUPPORTED_SAMPLER_KINDS == frozenset()


def test_sampling_is_refused(backend):
    async def go():
        handle, _ = await model(backend)
        with pytest.raises(UnsupportedFeatureError, match="sampling"):
            await backend.sample(handle, "req", [1], 1)
    run(go())


def test_both_settings_are_required():
    """Catches a server that starts with a rank count or a pass limit nobody chose."""
    with pytest.raises(ValidationError, match="pass_tokens"):
        TorchtitanConfig.from_env(environ={"TORCHTITAN_TRAIN_GPUS": "2"})
    config = TorchtitanConfig.from_env(environ={"TORCHTITAN_TRAIN_GPUS": "2", "TORCHTITAN_PASS_TOKENS": "4096"})
    assert (config.train_gpus, config.pass_tokens) == (2, 4096)
