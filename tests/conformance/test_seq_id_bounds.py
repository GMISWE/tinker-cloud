"""A sequence number outside SQLite's 64-bit INTEGER range is refused with 422 naming it, on every request that
stores one: a per-model seq_id (the futures table) and load_weights' model_seq_id (session_models). Unbounded,
the insert raises OverflowError and the client is answered 500. forward_backward's proto wire carries seq_id as
an int32, so only a JSON body can send such a number."""
import pytest

PAST = 2**63
BELOW = -(2**63) - 1


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id


def _batch():
    datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": [3, 4, 5]}]}, "loss_fn_inputs": {
        "weights": {"data": [1.0] * 3, "dtype": "float32", "shape": [3]},
        "target_tokens": {"data": [4, 5, 6], "dtype": "int64", "shape": [3]}}}
    return {"data": [datum], "loss_fn": "cross_entropy"}


# each route's body is otherwise valid, so seq_id is the only field refused
ROUTES = {
    "forward": lambda m: {"model_id": m, "forward_input": _batch()},
    "forward_backward": lambda m: {"model_id": m, "forward_backward_input": _batch()},
    "optim_step": lambda m: {"model_id": m, "adam_params": {"learning_rate": 1e-4}},
    "save_weights": lambda m: {"model_id": m, "path": "seq-bound"},
    "save_weights_for_sampler": lambda m: {"model_id": m, "path": "seq-bound"},
    "save_weights_external": lambda m: {"model_id": m, "path": "seq-bound"},
    "unload_model": lambda m: {"model_id": m},
}


def _post(server, route, model, seq_id):
    return server.post(f"/api/v1/{route}", {**ROUTES[route](model), "seq_id": seq_id})


def _refusal(r):
    return [(e["loc"], e["type"], e["input"]) for e in r.json()["detail"]]


def _loc(route):
    # forward_backward validates its body itself (_read_forward_backward_request), so its loc has no "body"
    return ["seq_id"] if route == "forward_backward" else ["body", "seq_id"]


@pytest.mark.parametrize("route", ROUTES)
def test_a_seq_id_past_sqlites_range_is_422_naming_it(server, model, route):
    """Catches a route whose request model keeps an unbounded seq_id: it answers 500."""
    r = _post(server, route, model, PAST)
    assert r.status_code == 422, (r.status_code, r.text)
    assert _refusal(r) == [(_loc(route), "less_than_equal", PAST)], r.text


def test_a_load_weights_seq_id_past_sqlites_range_is_422_naming_it(server, service_client):
    """Catches load_weights' seq_id left unbounded. load_weights looks its checkpoint up before it files the
    future, so a missing checkpoint is a 404 that hides the 500: this loads a saved one into a model just created."""
    saved = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).save_state("seq-bound")
    fresh = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id
    r = server.post("/api/v1/load_weights", {"model_id": fresh, "path": saved.result().path, "seq_id": PAST})
    assert r.status_code == 422, (r.status_code, r.text)
    assert _refusal(r) == [(["body", "seq_id"], "less_than_equal", PAST)], r.text


def test_a_create_via_load_model_seq_id_past_sqlites_range_is_422_naming_it(server, service_client):
    """Catches load_weights' model_seq_id left unbounded: create-via-load records it in session_models, and the
    insert answers 500."""
    saved = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).save_state("seq-bound-cvl")
    r = server.post("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"})
    assert r.status_code == 200, r.text
    r = server.post("/api/v1/load_weights", {"session_id": r.json()["session_id"], "model_seq_id": PAST,
                                              "path": saved.result().path})
    assert r.status_code == 422, (r.status_code, r.text)
    assert _refusal(r) == [(["body", "model_seq_id"], "less_than_equal", PAST)], r.text


def test_a_seq_id_below_sqlites_range_is_422_naming_it(server, model):
    """Catches a bound on the upper end alone: it passes this, and the insert overflows the same way."""
    r = _post(server, "forward", model, BELOW)
    assert r.status_code == 422, (r.status_code, r.text)
    assert _refusal(r) == [(["body", "seq_id"], "greater_than_equal", BELOW)], r.text


@pytest.mark.parametrize("seq_id", [
    2**63 - 1,   # catches an upper bound one short of SQLite's range
    -(2**63),    # catches a lower bound one short of SQLite's range
])
def test_the_ends_of_sqlites_range_are_accepted(server, model, seq_id):
    r = _post(server, "forward", model, seq_id)
    assert r.status_code == 200, (r.status_code, r.text)
