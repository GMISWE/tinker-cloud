"""A model or training run the server does not hold is named as forward_backward's 404 names it, at the route
and in a queued task's failed future. The services raised KeyError, and str() of a KeyError is the repr of its
argument: the client read "'Model nope not found'", quotes included."""
import pytest
import requests

from .conftest import API_KEY


@pytest.mark.parametrize("method,path,body,error", [
    # get_info: the 404 of the service's lookup, with no catch of its own in the route
    ("POST", "/api/v1/get_info", {"model_id": "nope"}, "Model nope not found"),
    # get_tokenizer: its catch-all except answers 500 unless the not-found error passes through it
    ("GET", "/api/v1/get_tokenizer?model_id=nope", None, "Model nope not found"),
    # delete_model: the delete the gateway's reaper sends
    ("POST", "/api/v1/delete_model", {"model_id": "nope"}, "Model nope not found"),
    # unload_model: refused at submit, before a task is queued
    ("POST", "/api/v1/unload_model", {"model_id": "nope"}, "Model nope not found"),
    # GET /training_runs/{id}: the stored run, not a model this engine holds
    ("GET", "/api/v1/training_runs/nope", None, "Training run nope not found"),
])
def test_an_unknown_model_is_404_naming_it_without_quotes(server, method, path, body, error):
    """Each case pins one route's own handler: the 404 names the id with no quotes around the message."""
    r = requests.request(method, server.base_url + path, json=body, headers={"X-API-Key": API_KEY}, timeout=30)
    assert r.status_code == 404, (r.status_code, r.text)
    assert r.json()["error"] == error, r.text


def test_an_unload_queued_behind_the_delete_fails_naming_the_model_without_quotes(service_client, server):
    """Catches the queued path: the task manager stores str() of a task's error, so a second unload accepted
    while the first one's delete ran failed its future with the KeyError's repr."""
    model_id = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result().model_id
    hold = server.gate / f"{model_id}.delete.hold"
    hold.touch()
    try:
        first = server.post("/api/v1/unload_model", {"model_id": model_id})
        second = server.post("/api/v1/unload_model", {"model_id": model_id})
    finally:
        hold.unlink()
    assert first.status_code == 200 and second.status_code == 200, (first.text, second.text)
    done = server.post("/api/v1/retrieve_future", {"request_id": first.json()["request_id"]}, timeout=60)
    assert done.status_code == 200, done.text
    failed = server.post("/api/v1/retrieve_future", {"request_id": second.json()["request_id"]}, timeout=60)
    assert failed.status_code == 400, failed.text
    assert failed.json()["error"] == f"Model {model_id} not found", failed.text


def test_a_save_queued_behind_the_delete_fails_naming_the_model_without_quotes(service_client, server):
    """Catches CheckpointService._client: a save accepted while the model's delete ran failed its future with the
    KeyError's repr, a path the unload case does not reach."""
    model_id = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result().model_id
    hold = server.gate / f"{model_id}.delete.hold"
    hold.touch()
    try:
        unload = server.post("/api/v1/unload_model", {"model_id": model_id})
        save = server.post("/api/v1/save_weights", {"model_id": model_id, "path": "after-delete"})
    finally:
        hold.unlink()
    assert unload.status_code == 200 and save.status_code == 200, (unload.text, save.text)
    done = server.post("/api/v1/retrieve_future", {"request_id": unload.json()["request_id"]}, timeout=60)
    assert done.status_code == 200, done.text
    failed = server.post("/api/v1/retrieve_future", {"request_id": save.json()["request_id"]}, timeout=60)
    assert failed.status_code == 400, failed.text
    assert failed.json()["error"] == f"Model {model_id} not found", failed.text
