"""The gateway opens the create bodies the engine accepts with NaN or Infinity in them. The engine parses with `json`,
which takes both; the gateway's parser refused them, so the engine made a model the gateway held no row for.
Before this `create_model` answered 400 naming the gateway's own header, and a create-via-load made a model that its
session did not list and that the reaper freed while the client used it."""
import json

import pytest
import requests

from .conftest import API_KEY, make_datum


def _future(server, request_id):
    r = server.post("/api/v1/retrieve_future", {"request_id": request_id}, timeout=60)
    assert r.status_code == 200, r.text


def _session(server) -> str:
    r = server.post("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _post_json(server, path: str, body: dict):
    r = server.post_raw(f"/api/v1/{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    assert r.status_code == 200, r.text
    _future(server, r.json()["request_id"])
    return r.json()["model_id"]


@pytest.fixture(scope="module")
def checkpoint(service_client):
    source = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    source.forward_backward([make_datum([3, 4, 5, 6])], "cross_entropy").result()
    return source.save_state("engine-parse").result().path


@pytest.mark.parametrize("value", [float("nan"), float("-inf")])
@pytest.mark.parametrize("path", ["create_model", "load_weights"])
def test_a_create_the_engine_parses_is_listed_in_its_session(server, checkpoint, path, value):
    session_id = _session(server)
    body = {"session_id": session_id, "model_seq_id": 0, "user_metadata": {"x": value}}
    body |= {"base_model": "fake/tiny"} if path == "create_model" else {"path": checkpoint}
    model_id = _post_json(server, path, body)
    r = requests.get(f"{server.base_url}/api/v1/sessions/{session_id}", headers={"X-API-Key": API_KEY}, timeout=30)
    assert r.json()["training_run_ids"] == [model_id], r.text
