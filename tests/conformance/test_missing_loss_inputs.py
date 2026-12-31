"""A forward or forward_backward datum missing an input the named loss reads is refused with 400 when
the request is posted. Before this the pass was queued and retrieve_future completed 200 on the fake
backend; verl, nemo_rl and miles filled the missing field and trained."""
import pytest

TOKENS = [3, 4, 5, 6]
N = len(TOKENS) - 1


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2)


def _ce_inputs(**keep):
    inputs = {
        "weights": {"data": [1.0] * N, "dtype": "float32", "shape": [N]},
        "target_tokens": {"data": TOKENS[1:], "dtype": "int64", "shape": [N]},
    }
    inputs.update(keep)
    return inputs


def _rl_inputs(**keep):
    inputs = {
        "logprobs": {"data": [-0.5] * N, "dtype": "float32", "shape": [N]},
        "advantages": {"data": [1.0] * N, "dtype": "float32", "shape": [N]},
    }
    inputs.update(keep)
    return inputs


def _post(server, model_id, path, key, loss_fn, inputs):
    datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS[:-1]}]},
             "loss_fn_inputs": inputs}
    return server.post(path, {"model_id": model_id, key: {"data": [datum], "loss_fn": loss_fn}})


@pytest.mark.parametrize("path, key", [
    ("/api/v1/forward", "forward_input"),
    ("/api/v1/forward_backward", "forward_backward_input"),
])
@pytest.mark.parametrize("loss_fn, inputs, missing", [
    ("cross_entropy", _ce_inputs(), "weights"),
    ("cross_entropy", _ce_inputs(), "target_tokens"),
    ("importance_sampling", _rl_inputs(), "logprobs"),
    ("ppo", _rl_inputs(), "advantages"),
])
def test_a_missing_loss_input_is_400_naming_the_datum_and_the_field(server, model, path, key, loss_fn, inputs, missing):
    """A check on forward_backward alone queues the same body posted to forward."""
    body = dict(inputs)
    del body[missing]
    r = _post(server, model.model_id, path, key, loss_fn, body)
    assert r.status_code == 400, (r.status_code, r.text)
    assert r.json()["error"] == f"loss_fn_inputs[{missing!r}] of datum 0 is missing"
    assert "request_id" not in r.json()


def test_a_complete_cross_entropy_and_rl_pass_still_run(server, model):
    """A refusal of every optional key would 400 a complete SFT or RL datum."""
    for loss_fn, inputs in (("cross_entropy", _ce_inputs()), ("importance_sampling", _rl_inputs())):
        r = _post(server, model.model_id, "/api/v1/forward_backward", "forward_backward_input", loss_fn, inputs)
        assert r.status_code == 200, (r.status_code, r.text)
        done = server.post("/api/v1/retrieve_future", {"request_id": r.json()["request_id"]}, timeout=60)
        assert done.status_code == 200, done.text
