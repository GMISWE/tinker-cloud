"""The teardown of a failed create_model releases everything it can: a kill or removal that Ray refuses is
logged, any other error surfaces, and neither leaves a later resource held."""
from types import SimpleNamespace

import pytest
from ray.exceptions import RayActorError

from tinkercloud.training.backends.miles import backend as miles_backend
from tinkercloud.training.backends.miles.backend import MilesBackend

ACTORS = ("actor0", "actor1")
EVERYTHING = [("kill", "actor0"), ("kill", "actor1"), ("kill", "rollout"), ("kill", "controller"), ("placement", "pg")]


@pytest.fixture
def cleanup():
    return {
        "train_group": SimpleNamespace(_actor_handles=list(ACTORS)),
        "rollout_manager": "rollout",
        "controller": "controller",
        "pgs": {"train": ("pg", [], []), "rollout": ("pg", [], [])},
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
    calls, _ = release
    MilesBackend._teardown_partial(cleanup)
    assert calls == EVERYTHING


def test_a_create_that_failed_before_anything_booted_releases_nothing(release):
    calls, _ = release
    MilesBackend._teardown_partial({})
    assert calls == []


@pytest.mark.parametrize("refused", ["actor0", "rollout", "controller", "pg"])
def test_a_release_ray_refuses_is_logged_and_the_rest_is_still_released(cleanup, release, caplog, refused):
    calls, fail = release
    fail[refused] = RayActorError()
    MilesBackend._teardown_partial(cleanup)
    assert calls == EVERYTHING
    assert "not killed" in caplog.text or "not removed" in caplog.text


@pytest.mark.parametrize("broken", ["actor0", "controller", "pg"])
def test_an_error_that_is_not_ray_refusing_surfaces_after_the_rest_is_released(cleanup, release, broken):
    calls, fail = release
    fail[broken] = ValueError("ray.kill() only supported for actors")
    with pytest.raises(ValueError, match="only supported for actors"):
        MilesBackend._teardown_partial(cleanup)
    assert calls == EVERYTHING
