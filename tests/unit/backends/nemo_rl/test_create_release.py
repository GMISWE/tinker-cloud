"""A create_model that fails after the clusters exist releases them: no handle reaches the service to do it."""
import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.nemo_rl import backend as nb
from tests.fakes.nemo_rl_cluster import Cluster, stub_builder


def split_backend(monkeypatch, calls, urls, raw_config):
    """A split-mode backend (two inference GPUs, so two leaders expected) whose engine reports `urls`."""
    monkeypatch.setattr(nb, "read_raw_hf_config", lambda _: raw_config)
    generation = SimpleNamespace(dp_openai_server_base_urls=urls)
    monkeypatch.setattr(nb, "_init_nemo_rl_components", lambda **_: (
        object(), generation, Cluster("train", calls), Cluster("inference", calls), None, None, 1))
    backend = nb.NemoRLBackend({"colocated": False, "inference_gpus": 2})
    backend._builder = stub_builder()
    return backend


def create(backend):
    async def run():
        try:
            return await backend.create_model("m", "r", "fake/tiny", 4, optimizer="adamw")
        finally:
            await backend.close()
    return asyncio.run(run())


TEXT_MODEL = {"architectures": ["LlamaForCausalLM"]}
TWO_LEADERS = ["http://a:1/v1", "http://b:1/v1"]


def test_a_leader_count_mismatch_releases_both_clusters(monkeypatch):
    """Regression guarded: the leader-count refusal kept both placement groups held."""
    calls = []
    backend = split_backend(monkeypatch, calls, ["http://a:1/v1"], TEXT_MODEL)
    with pytest.raises(BackendError, match=r"1 vLLM leader\(s\) reported, expected 2"):
        create(backend)
    assert calls == ["inference", "train"]


def test_a_worker_without_an_http_server_releases_both_clusters(monkeypatch):
    """Regression guarded: a worker without a server kept both placement groups held. The only case that
    raises while the server roots are read, so a release that starts after that read fails here alone."""
    calls = []
    backend = split_backend(monkeypatch, calls, ["http://a:1/v1", None], TEXT_MODEL)
    with pytest.raises(BackendError, match="reported no HTTP server"):
        create(backend)
    assert calls == ["inference", "train"]


def test_a_failed_image_preprocessor_releases_both_clusters(monkeypatch):
    """Regression guarded: a VLM whose preprocessor raised kept both placement groups held. The only case
    whose error is not a BackendError, so a release kept to BackendError fails here alone."""
    calls = []
    backend = split_backend(monkeypatch, calls, TWO_LEADERS, {"architectures": ["X"], "vision_config": {}})
    image_utils = ModuleType("tinkercloud.training.backends.nemo_rl.image_utils")

    def refuse(_hf_path):
        raise RuntimeError("no processor")
    setattr(image_utils, "ImagePreprocessor", refuse)
    monkeypatch.setitem(sys.modules, image_utils.__name__, image_utils)
    with pytest.raises(BackendError, match="no processor") as raised:
        create(backend)
    assert isinstance(raised.value.original_error, RuntimeError)
    assert calls == ["inference", "train"]


def test_a_created_model_keeps_its_clusters(monkeypatch):
    """Regression guarded: a release on the success path (a `finally`) would free a live model's GPUs."""
    calls = []
    create(split_backend(monkeypatch, calls, TWO_LEADERS, TEXT_MODEL))
    assert calls == []
