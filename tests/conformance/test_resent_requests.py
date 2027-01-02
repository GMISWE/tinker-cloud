"""A request sent again with its seq_id gets the first one's request_id, whatever the first one or a later request
changed on the server since."""
import pytest
import requests

from .conftest import API_KEY


def _done(server, submitted) -> str:
    """The request_id of a submitted request, once its future has completed."""
    assert submitted.status_code == 200, submitted.text
    request_id = submitted.json()["request_id"]
    future = server.post("/api/v1/retrieve_future", {"request_id": request_id}, timeout=60)
    assert future.status_code == 200, future.text
    return request_id


def _saved(service_client) -> str:
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).save_state("w").result().path


@pytest.mark.parametrize("made_by", ["create_model", "load_weights"])
def test_a_resent_unload_gets_the_first_request_once_the_model_is_gone(service_client, server, made_by):
    """Catches the check for a held model running before the lookup: 404 to the resend. `load_weights` makes a model
    whose id names no engine and whose gateway row goes with the unload: it catches the gateway answering the resend."""
    if made_by == "create_model":
        model_id = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id
    else:
        model_id = service_client.create_training_client_from_state(_saved(service_client)).model_id
    unload = {"model_id": model_id, "seq_id": 1005}   # clear of the SDK's own seq_ids
    first = _done(server, server.post("/api/v1/unload_model", unload))

    assert _done(server, server.post("/api/v1/unload_model", unload)) == first
    # no seq_id, or another one: a new request, for a model that is gone
    for other in ({"model_id": model_id}, {"model_id": model_id, "seq_id": 1006}):
        r = server.post("/api/v1/unload_model", other)
        assert r.status_code == 404 and model_id in r.json()["error"], r.text
    r = server.post("/api/v1/unload_model", {**unload, "type": "another"})
    assert r.status_code == 400 and "different payload" in r.json()["error"], r.text


@pytest.mark.parametrize("since", ["checkpoint deleted", "model trained", "model unloaded"])
def test_a_resent_load_gets_the_first_request_whatever_happened_since(service_client, server, since):
    """Each case catches the lookup moving behind one check of load_weights: of the checkpoint (404), of a model that
    has trained (400), of a model that is held (404)."""
    path = _saved(service_client)
    model_id = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id
    load = {"model_id": model_id, "seq_id": 1, "path": path, "optimizer": False}
    first = _done(server, server.post("/api/v1/load_weights", load))
    if since == "checkpoint deleted":
        run, checkpoint = path.removeprefix("tinker://").split("/", 1)
        r = requests.delete(f"{server.base_url}/api/v1/training_runs/{run}/checkpoints/{checkpoint}",
                            headers={"X-API-Key": API_KEY}, timeout=30)
        assert r.status_code == 204, r.text
    elif since == "model trained":
        _done(server, server.post("/api/v1/optim_step", {"model_id": model_id, "seq_id": 2,
                                                         "adam_params": {"learning_rate": 0.1}}))
    else:
        _done(server, server.post("/api/v1/unload_model", {"model_id": model_id}))

    assert _done(server, server.post("/api/v1/load_weights", load)) == first
    r = server.post("/api/v1/load_weights", {**load, "optimizer": True})
    assert r.status_code == 400 and "different payload" in r.json()["error"], r.text
