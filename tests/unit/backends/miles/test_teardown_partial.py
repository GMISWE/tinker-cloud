"""The release of a miles group tries every kill and removal: a failed one surfaces after the rest, and a
failed create's teardown leaves the create's own error the one the caller sees."""
import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest
from ray.exceptions import RayActorError

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.miles import backend as miles_backend
from tinkercloud.training.backends.miles.backend import MilesBackend

ACTORS = ("actor0", "actor1")
ARGS = SimpleNamespace(multi_lora=False, actor_num_nodes=1, actor_num_gpus_per_node=1)
PGS = {"actor": ("pg", [], []), "rollout": ("pg", [], [])}
EVERYTHING = [("kill", "controller"), ("kill", "actor0"), ("kill", "actor1"), ("kill", "rollout"), ("placement", "pg")]


@pytest.fixture
def cleanup():
    return {
        "train_group": SimpleNamespace(_actor_handles=list(ACTORS)),
        "rollout_manager": "rollout",
        "controller": "controller",
        "pgs": PGS,
    }


@pytest.fixture
def release(monkeypatch):
    """Records each release; `fail[name]` is the error that release raises."""
    calls, fail = [], {}

    def kill(actor, **kwargs):
        calls.append(("kill", actor))
        if actor in fail:
            raise fail[actor]

    def remove_placement_group(pg):
        calls.append(("placement", pg))
        if pg in fail:
            raise fail[pg]

    monkeypatch.setattr(miles_backend.ray, "kill", kill)
    monkeypatch.setattr(miles_backend.ray.util, "remove_placement_group", remove_placement_group)
    return calls, fail


def test_everything_the_failed_create_booted_is_released_once(cleanup, release):
    """Regression guarded: a placement group shared by two roles removed twice, or a booted part skipped."""
    calls, _ = release
    MilesBackend._teardown_partial(cleanup)
    assert calls == EVERYTHING


def test_a_create_that_failed_before_anything_booted_releases_nothing(release):
    """Regression guarded: a teardown that reads a part the create never reached raises instead."""
    calls, _ = release
    MilesBackend._teardown_partial({})
    assert calls == []


@pytest.mark.parametrize("broken", ["controller", "actor0", "rollout", "pg"])
@pytest.mark.parametrize("error", [RayActorError(), ValueError("ray.kill() only supported for actors")])
def test_a_failed_release_surfaces_after_the_rest_is_released(cleanup, release, broken, error):
    """Regression guarded: a failed release swallowed, or raised before the later releases."""
    calls, fail = release
    fail[broken] = error
    with pytest.raises(type(error)) as raised:
        MilesBackend._teardown_partial(cleanup)
    assert raised.value is error
    assert calls == EVERYTHING


def test_a_delete_releases_everything_after_a_failed_release(release):
    """Regression guarded: the delete path's release stopped at the first failed kill and kept the later
    actors and the placement groups held."""
    calls, fail = release
    fail["actor0"] = RayActorError()
    with pytest.raises(RayActorError):
        asyncio.run(miles_backend._tear_down_group(
            None, SimpleNamespace(_actor_handles=list(ACTORS)), "rollout", PGS))
    assert calls == EVERYTHING[1:]


def test_two_failed_releases_raise_the_first_with_the_later_as_a_note(cleanup, release, caplog):
    """Regression guarded: a release path that raises one failure and drops the other (an ExitStack drops
    the earlier one)."""
    calls, fail = release
    fail["actor0"], fail["pg"] = ValueError("first"), RayActorError()
    with pytest.raises(ValueError, match="first") as raised:
        MilesBackend._teardown_partial(cleanup)
    assert any("releasing placement group 'pg' also failed" in note for note in raised.value.__notes__)
    assert "train actor 'actor0' not released" in caplog.text and "placement group 'pg' not released" in caplog.text
    assert calls == EVERYTHING


def test_a_cancelled_delete_stays_cancelled_when_a_release_fails(release):
    """Regression guarded: a release error raised in the delete's teardown replaced the cancellation, so
    the caller saw a release error and the task carried on as if it had not been cancelled."""
    calls, fail = release
    fail["actor0"] = RayActorError()

    async def stop():
        raise asyncio.CancelledError()
    controller = SimpleNamespace(stop=SimpleNamespace(remote=stop))
    with pytest.raises(asyncio.CancelledError) as raised:
        asyncio.run(miles_backend._tear_down_group(
            controller, SimpleNamespace(_actor_handles=list(ACTORS)), "rollout", PGS))
    assert any("release after this error also failed" in note for note in raised.value.__notes__)
    assert calls == [("kill", controller)] + EVERYTHING[1:]


def booting_backend(monkeypatch, tmp_path, init):
    """A backend whose create boots placement groups, a rollout manager and the train actors, then awaits
    `init()` for the train group's init."""
    monkeypatch.setattr(miles_backend, "read_raw_hf_config", lambda _: {"architectures": ["LlamaForCausalLM"]})
    placement = ModuleType("miles.ray.placement_group")
    setattr(placement, "create_placement_groups", lambda args: PGS)
    setattr(placement, "create_rollout_manager", lambda args, pg: ("rollout", None))
    tinker_group = ModuleType("miles.ray.tinker_group")
    setattr(tinker_group, "TinkerTrainGroup", lambda **_: SimpleNamespace(_actor_handles=list(ACTORS), init=init))
    for name, module in (("miles", ModuleType("miles")), ("miles.ray", ModuleType("miles.ray")),
                         (placement.__name__, placement), (tinker_group.__name__, tinker_group)):
        monkeypatch.setitem(sys.modules, name, module)
    backend = MilesBackend()
    backend._builder = SimpleNamespace(build_args=lambda **_: (ARGS, "/hf"))
    return backend, lambda: backend.create_model("m", "r", "fake/tiny", 4, native_root=tmp_path, optimizer="adam")


def test_a_teardown_error_leaves_the_create_error_the_one_raised(monkeypatch, tmp_path, release):
    """Regression guarded: the teardown's own error replaced the create's, so the client saw a teardown
    message and create_model raised something other than a BackendError."""
    calls, fail = release
    fail["pg"] = ValueError("placement group already removed")

    async def init():
        raise RuntimeError("actor init failed")
    _, create = booting_backend(monkeypatch, tmp_path, init)
    with pytest.raises(BackendError, match="actor init failed") as raised:
        asyncio.run(create())
    assert isinstance(raised.value.original_error, RuntimeError)
    assert any("placement group already removed" in note for note in raised.value.__notes__)
    assert calls == EVERYTHING[1:]


def test_a_cancelled_create_releases_what_it_booted(monkeypatch, tmp_path, release):
    """Regression guarded: a cancellation (not an Exception) skipped the teardown and kept the actors and
    the placement groups held."""
    calls, _ = release
    started = asyncio.Event()

    async def init():
        started.set()
        await asyncio.Event().wait()
    _, create = booting_backend(monkeypatch, tmp_path, init)

    async def run():
        task = asyncio.create_task(create())
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
    assert calls == EVERYTHING[1:]
