"""`record_stability_info`: the SDK sends it on every sampling request, false by default. The server keeps no
stability records, so `true` is refused by name; `false` and absent are served."""
import asyncio
import os

import pytest
from fastapi import HTTPException

from tinkercloud.training.backends.fake.backend import FakeBackend
from tinkercloud.training.checkpoints.store import CheckpointStore
from tinkercloud.training.core.loss_registry import UNSERVED_LOSS_FNS
from tinkercloud.training.models.requests import ASampleRequest
from tinkercloud.training.routers.sampling import asample
from tinkercloud.training.services.sampling_service import SamplingService
from tinkercloud.training.state.records import Records
from tinkercloud.training.storage.sample_futures import SampleFutureStore
from tinkercloud.training.utils import helpers

MODEL_ID = "model_t_0123456789abcdef"


def _asample(tmp_path, monkeypatch, **fields) -> str:
    """The status of one asample through the route's handler on the fake backend."""
    monkeypatch.setattr(helpers, "_ENGINE_NAME", "t")

    async def exercise() -> str:
        backend = FakeBackend()
        handle = await backend.create_model(MODEL_ID, "r1", "fake/tiny", 0, optimizer="adamw")
        futures = SampleFutureStore()
        request = ASampleRequest.model_validate({"prompt": {"tokens": [1, 2]}, "sampling_params": {"max_tokens": 2},
                                                 "sampling_session_id": "s1", **fields})
        op = await asample(request, None, SamplingService(backend), futures, {MODEL_ID: {"backend_handle": handle}},
                           CheckpointStore(tmp_path / "ckpt", Records(os.environ["TINKERCLOUD_STATE_URL"]), "t"),
                           x_model_id=MODEL_ID, x_pinned_version=None, x_base_model=None)
        future = futures.get(op.request_id)
        assert future is not None
        await future.done.wait()
        return future.status
    return asyncio.run(exercise())


def test_record_stability_info_true_is_400_saying_why_and_what_to_use(tmp_path, monkeypatch):
    """Catches the field dropped without a word, and a refusal that names it alone: tinker-cookbook's RL loop sets it for its
    default loss, so its user, who set neither, was not told that the loss is the cause or which one to use."""
    with pytest.raises(HTTPException) as refused:
        _asample(tmp_path, monkeypatch, record_stability_info=True)
    assert refused.value.status_code == 400
    assert refused.value.detail == ("record_stability_info is unsupported on this server. It is for training with stable_reinforce, "
                                    "and " + UNSERVED_LOSS_FNS["stable_reinforce"])


@pytest.mark.parametrize("fields", [{"record_stability_info": False}, {}], ids=["false", "absent"])
def test_record_stability_info_false_or_absent_is_served(tmp_path, monkeypatch, fields):
    """Catches a refusal of the SDK's default: the SDK sends false on every request, so refusing the field's
    presence would fail every sample."""
    assert _asample(tmp_path, monkeypatch, **fields) == "completed"
