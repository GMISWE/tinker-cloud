"""verl's create_model before the workers boot. The backend module imports verl only inside its methods, so this
runs where verl is not installed."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.verl import backend as verl_backend
from tinkercloud.training.backends.verl.backend import VerlBackend


def test_build_args_runs_off_the_event_loop(monkeypatch):
    """Catches build_args called on the event loop: it reads the model's config.json for the LoRA targets, and
    every request the engine serves waits on that read."""
    built_on = []

    def build_args(**kwargs):
        built_on.append(threading.current_thread())
        raise RuntimeError("stop before the workers boot")
    monkeypatch.setattr(verl_backend, "read_raw_hf_config", lambda base_model: {"model_type": "qwen3"})
    backend = VerlBackend()
    monkeypatch.setattr(backend, "_builder", SimpleNamespace(build_args=build_args))
    with pytest.raises(BackendError, match="stop before the workers boot"):
        asyncio.run(backend.create_model("m", "r", "org/model", 4, optimizer="adamw"))   # its loop runs on this thread
    assert len(built_on) == 1 and built_on[0] is not threading.current_thread()
