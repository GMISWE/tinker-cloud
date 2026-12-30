"""routers.sampling: a prompt the router cannot read is a client error, refused before anything is queued."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tinkercloud.training.config import AuthConfig
from tinkercloud.training.core.runtime_state import TrainingRuntimeState
from tinkercloud.training.routers import sampling
from tinkercloud.training.storage.sample_futures import SampleFutureStore
from tinkercloud.training.utils import helpers
from tinkercloud.training.utils.auth import APIKeyAuth


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(helpers, "_ENGINE_NAME", "fake")
    app = FastAPI()
    app.include_router(sampling.router)
    app.state.auth = APIKeyAuth(AuthConfig(api_key="k"))
    app.state.runtime = TrainingRuntimeState()
    app.state.sample_futures = SampleFutureStore()
    # the prompt is read before the sampler is resolved, so neither is consulted
    app.state.sampling_service = SimpleNamespace()
    app.state.checkpoint_store = SimpleNamespace()
    with TestClient(app, headers={"X-API-Key": "k"}) as c:
        yield c, app.state.sample_futures


@pytest.mark.parametrize("prompt", [
    {"chunks": []}, {"tokens": []}, {},
    # the SDK's ModelInput.from_ints([]): one chunk holding no tokens; was queued as an empty prompt
    {"chunks": [{"type": "encoded_text", "tokens": []}]},
])
def test_a_prompt_with_no_tokens_is_a_400_and_registers_no_sample(client, prompt):
    c, sample_futures = client
    response = c.post("/api/v1/asample", json={
        "prompt": prompt, "sampling_session_id": "s", "seq_id": 0, "sampling_params": {"max_tokens": 4},
    })
    assert response.status_code == 400
    assert "prompt" in response.json()["detail"]
    assert sample_futures.register("r2", "asample", None, "s", 0, {}) == "r2"


@pytest.mark.parametrize("chunk", [
    {"type": "image", "data": "AAAA", "format": "png", "expected_tokens": 4},
    {"type": "image_asset_pointer", "location": "s3://bucket/key", "format": "png", "expected_tokens": 4},
    {"location": "s3://bucket/key", "format": "png", "expected_tokens": 4},   # a client that drops defaults
])
def test_a_prompt_with_an_image_is_a_400_that_names_text_only_sampling(client, chunk):
    """Catches an image prompt answered 422 "tokens: Field required", which reads as a malformed request (the
    SDK's ModelInput takes image chunks), and one whose image is dropped and its text sampled alone."""
    c, sample_futures = client
    response = c.post("/api/v1/asample", json={
        "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}, chunk]},
        "sampling_session_id": "s", "seq_id": 0, "sampling_params": {"max_tokens": 4},
    })
    assert response.status_code == 400
    assert "chunk 1 of the prompt is not text, and sampling is served text-only" in response.json()["detail"]
    assert sample_futures.register("r2", "asample", None, "s", 0, {}) == "r2"


@pytest.mark.parametrize("prompts, detail", [
    ([[]], "No tokens found in prompts [0]"),   # one prompt with no tokens; was sampled as an empty prompt
    ([], "No prompts given"),                   # no prompts; was registered and resolved to zero sequences
    # an empty prompt after a non-empty one; a check of prompts[0] alone lets it through, and a detail
    # that names index 0 is wrong
    ([[5, 6, 7], []], "No tokens found in prompts [1]"),
])
def test_sample_with_a_prompt_of_no_tokens_is_a_400_and_registers_no_sample(client, prompts, detail):
    c, sample_futures = client
    # a base-model sampler names its model in a header, so the route resolves its target without the
    # store; without the check the request is registered and answered 200
    response = c.post("/api/v1/sample", headers={helpers.BASE_MODEL_HEADER: "fake/tiny"}, json={
        "prompts": prompts, "sampling_session_id": "s", "seq_id": 0, "sampling_params": {"max_tokens": 4},
    })
    assert response.status_code == 400
    assert response.json()["detail"] == detail
    assert sample_futures.register("r2", "sample", None, "s", 0, {}) == "r2"
