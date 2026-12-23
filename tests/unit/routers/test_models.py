"""The create route passes the backend a GPU count even when only a parallelism degree was given."""
import os
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tinkercloud.training.api import create_app
from tinkercloud.training.config import TrainingConfig
from tinkercloud.training.utils import helpers


@pytest.mark.parametrize("needs_gpus, parallelism, expected", [
    (True, {"tensor_parallel_size": 2}, 4),   # partial settings must not replace detection with None
    (False, {"num_gpus": None}, 0),          # an explicit null still means no override
    (True, {"num_gpus": 2}, 2),              # a supplied count still wins
])
def test_create_keeps_the_gpu_count_with_parallelism(tmp_path, monkeypatch, needs_gpus, parallelism, expected):
    monkeypatch.setenv("NUM_GPUS", "4")
    monkeypatch.setattr(helpers, "_ENGINE_NAME", None)
    config = TrainingConfig.from_env(
        {"backend": {"backend_type": "fake"}, "external_weights": {"url_signing_key": "k"}},
        environ={"TINKER_API_KEY": "k", "METADATA_DIR": str(tmp_path / "meta"),
                 "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "ckpt"),
                 "TINKERCLOUD_STATE_URL": os.environ["TINKERCLOUD_STATE_URL"]})
    app = create_app(config)
    with TestClient(app, headers={"X-API-Key": "k"}) as client:
        backend = app.state.backend
        monkeypatch.setattr(backend, "needs_gpus", needs_gpus)
        create = AsyncMock(wraps=backend.create_model)
        monkeypatch.setattr(backend, "create_model", create)
        request = {"session_id": "s", "model_seq_id": 1, "base_model": "fake/tiny", "parallelism_config": parallelism}
        response = client.post("/api/v1/create_model", json=request, headers={"X-Model-Id": helpers.generate_model_id()})
        assert response.status_code == 200, response.text
        result = client.post("/api/v1/retrieve_future", json={"request_id": response.json()["request_id"]})
        assert result.status_code == 200, result.text
        args = create.await_args.kwargs
        assert args["num_gpus"] == expected
        # Miles also reads the count from the parallelism dict when it is present.
        assert args["parallelism"].get("num_gpus", expected) == expected
