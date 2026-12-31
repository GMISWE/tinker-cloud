"""A string the server would store that holds a lone surrogate (JSON's \\ud800) is refused with 400 naming its field.
It was accepted before, and from then on every listing that held the record answered 500, for every client."""
import json

import pytest
import requests

from .conftest import API_KEY, make_datum

BAD = "\ud800"


def _post(server, path: str, body: dict):
    # json.dumps writes the surrogate as its \ud800 escape
    return server.post_raw(f"/api/v1/{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})


def _get(server, path: str):
    return requests.get(f"{server.base_url}/api/v1/{path}", headers={"X-API-Key": API_KEY}, timeout=30)


def _session(server) -> str:
    r = server.post("/api/v1/create_session", {"tags": [], "sdk_version": "t"})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


def _refused(r, field: str):
    assert r.status_code == 400, (r.status_code, r.text)
    assert r.json()["error"] == f"{field} holds a lone surrogate, which is not valid Unicode"


@pytest.fixture(scope="module")
def model(service_client):
    client = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    client.forward_backward([make_datum([3, 4, 5, 6])], "cross_entropy").result()
    return client.model_id, client.save_state("surrogate").result().path


@pytest.mark.parametrize("field,value", [("user_metadata", {"a": BAD}), ("user_metadata", {BAD: "a"}),
                                          ("user_metadata", {"a": [BAD]}), ("display_name", BAD)])
def test_a_session_is_not_stored_with_one(server, field, value):
    _refused(_post(server, "create_session", {"tags": [], "sdk_version": "t", field: value}), field)
    r = server.post("/api/v1/sessions/search", {})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("path", ["save_weights", "save_weights_for_sampler"])
def test_a_checkpoint_is_not_saved_with_one(server, model, path):
    _refused(_post(server, path, {"model_id": model[0], "path": "bad", "user_metadata": {"a": BAD}}), "user_metadata")
    for listing in ("checkpoints", "training_runs"):
        r = _get(server, listing)
        assert r.status_code == 200, (listing, r.status_code, r.text)


@pytest.mark.parametrize("path", ["create_model", "load_weights"])
def test_a_training_run_is_not_created_with_one(server, model, path):
    body = {"session_id": _session(server), "model_seq_id": 0, "user_metadata": {"a": BAD}}
    body |= {"base_model": "fake/tiny"} if path == "create_model" else {"path": model[1]}
    _refused(_post(server, path, body), "user_metadata")
    r = _get(server, "training_runs")
    assert r.status_code == 200, (r.status_code, r.text)


def test_a_surrogate_pair_is_stored(server):
    """A character past U+FFFF travels as two surrogate escapes and is one valid character."""
    r = _post(server, "create_session", {"tags": [], "sdk_version": "t", "display_name": "\U0001f600"})
    assert r.status_code == 200, r.text
    r = _get(server, f"sessions/{r.json()['session_id']}")
    assert r.json()["display_name"] == "\U0001f600", r.text
