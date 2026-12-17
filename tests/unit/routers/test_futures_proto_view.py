"""A proto retrieve of a stored future answers the view stored at completion and never builds one."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tinkercloud.training.config import AuthConfig
from tinkercloud.training.core.runtime_state import TrainingRuntimeState
from tinkercloud.training.proto import PROTO_CONTENT_TYPE
from tinkercloud.training.routers import futures
from tinkercloud.training.storage.futures import FuturesStorage
from tinkercloud.training.storage.sample_futures import SampleFutureStore
from tinkercloud.training.utils.auth import APIKeyAuth


@pytest.fixture
def client(tmp_path):
    store = FuturesStorage(tmp_path / "futures.db")
    app = FastAPI()
    app.include_router(futures.router)
    app.state.futures_storage = store
    app.state.sample_futures = SampleFutureStore()
    app.state.runtime = TrainingRuntimeState()
    app.state.auth = APIKeyAuth(AuthConfig(api_key="test-key"))
    try:
        with TestClient(app, headers={"X-API-Key": "test-key", "Accept": PROTO_CONTENT_TYPE}) as c:
            yield c, store
    finally:
        store.close()


@pytest.mark.parametrize("operation, result", [
    ("sample", {"sequences": [], "type": "sample"}),
    ("forward_backward", {"metrics": {}, "loss_fn_outputs": [], "loss_fn_output_type": "TensorData"}),
])
def test_a_completed_future_without_a_proto_view_is_a_server_error(client, operation, result):
    """Catches a retrieve that builds the view after completion: it answered 200 for a sample row and
    stored the view, and an HTTPException 500 for a forward_backward row, hiding the writer's bug."""
    c, store = client
    store.save_future("r1", operation, {}, model_id="m")
    assert store.update_status("r1", "completed", result)

    with pytest.raises(RuntimeError, match=f"completed {operation} future r1 has no proto view"):
        c.post("/api/v1/retrieve_future", json={"request_id": "r1"})
    store._cache.clear()
    assert store.get_future("r1")["result_proto"] is None


def test_a_stored_proto_view_is_returned_as_stored(client):
    """Catches a retrieve that re-encodes the result instead of answering the bytes stored at completion."""
    c, store = client
    store.save_future("r1", "sample", {}, model_id="m")
    assert store.update_status("r1", "completed", {"sequences": [], "type": "sample"}, result_proto=b"\x0a\x01x")

    response = c.post("/api/v1/retrieve_future", json={"request_id": "r1"})
    assert response.status_code == 200
    assert response.headers["content-type"] == PROTO_CONTENT_TYPE
    assert response.content == b"\x0a\x01x"
