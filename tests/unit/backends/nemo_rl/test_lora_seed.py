"""A create_model whose LoRA seed the NeMo RL Megatron worker cannot start from (Megatron-Bridge's RNG setup
asserts a seed above 0) answers 400 naming the seed, before any worker is built; the DTensor worker takes any
seed. Through the server's create route and its future, with the nemo_rl backend's create_model."""
import os

import pytest
from fastapi.testclient import TestClient

from tinkercloud.training.api import create_app
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl import builder as builder_module
from tinkercloud.training.config import TrainingConfig
from tinkercloud.training.utils import helpers

from .test_builder import LLAMA

pytestmark = pytest.mark.usefixtures("state_server")   # create_app needs one


class _WorkersReached(Exception):
    """Raised where create_model would build the workers: the request passed every check before them."""


def _create(tmp_path, monkeypatch, megatron: bool, seed: int):
    """(status, body) of the create's future, and the seeds create_model reached the workers with."""
    reached = []

    def build_workers(**kwargs):
        reached.append(kwargs["config_dict"]["policy"].get("seed"))
        raise _WorkersReached("reached the workers")

    monkeypatch.setattr(nb, "read_raw_hf_config", lambda base_model: LLAMA)
    monkeypatch.setattr(builder_module, "read_raw_hf_config", lambda base_model: LLAMA)
    monkeypatch.setattr(nb, "_init_nemo_rl_components", build_workers)
    monkeypatch.setenv("NUM_GPUS", "2")
    monkeypatch.setattr(helpers, "_ENGINE_NAME", None)
    config = TrainingConfig.from_env(
        {"backend": {"backend_type": "fake"}, "external_weights": {"url_signing_key": "k"}},
        environ={"TINKER_API_KEY": "k", "METADATA_DIR": str(tmp_path / "meta"),
                 "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "ckpt"),
                 "TINKERCLOUD_STATE_URL": os.environ["TINKERCLOUD_STATE_URL"]})
    app = create_app(config)
    nemo_rl = nb.NemoRLBackend({"megatron": megatron})
    with TestClient(app, headers={"X-API-Key": "k"}) as client:
        # the server's backend serves the create with nemo_rl's create_model
        monkeypatch.setattr(app.state.backend, "create_model", nemo_rl.create_model)
        request = {"session_id": "s", "model_seq_id": 1, "base_model": "meta-llama/Llama-3.1-8B",
                   "lora_config": {"rank": 16, "seed": seed}}
        submitted = client.post("/api/v1/create_model", json=request, headers={"X-Model-Id": helpers.generate_model_id()})
        assert submitted.status_code == 200, submitted.text
        result = client.post("/api/v1/retrieve_future", json={"request_id": submitted.json()["request_id"]})
    return result.status_code, result.text, reached


@pytest.mark.parametrize("seed", [0, -1])
def test_a_seed_below_one_on_megatron_is_refused_naming_it(tmp_path, monkeypatch, seed):
    """Regression guarded: the seed passed to the Megatron workers, whose RNG setup asserts inside the
    create after the GPUs were taken; a check that read the environment's worker choice, not the built
    config the workers start from."""
    status, detail, reached = _create(tmp_path, monkeypatch, megatron=True, seed=seed)
    assert status == 400 and f"seed {seed}" in detail
    assert reached == []


@pytest.mark.parametrize("megatron, seed", [(False, 0), (False, -1), (True, 1)])
def test_a_seed_the_worker_takes_is_not_refused(tmp_path, monkeypatch, megatron, seed):
    """Regression guarded: the refusal applied to the DTensor worker, which seeds torch with any value, or to
    a positive seed."""
    status, detail, reached = _create(tmp_path, monkeypatch, megatron=megatron, seed=seed)
    assert status == 400 and "reached the workers" in detail
    assert reached == [seed]
