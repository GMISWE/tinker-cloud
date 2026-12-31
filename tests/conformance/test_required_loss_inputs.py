"""A training pass cannot replace missing loss inputs with zeros, ones, or another loss."""
import copy

import pytest

from tinkercloud.training.proto import tinker_public_pb2 as pb

from .test_loss_fns import _fb_body as json_body
from .test_non_finite_inputs import ARRIVALS, N, TOKENS, _post
from .test_proto_wire import PROTO, _fb_body as proto_body, _retrieve


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("loss_fn,inputs,missing", [
    ("cross_entropy", {}, ["weights"]),
    ("importance_sampling", {"weights": [1.0] * N}, ["logprobs", "advantages"]),
    *[(loss, {"advantages": [1.0] * N}, ["logprobs"])
      for loss in ("importance_sampling", "ppo", "cispo", "gspo")],
    *[(loss, {"logprobs": [-0.5] * N}, ["advantages"])
      for loss in ("importance_sampling", "ppo", "cispo", "gspo")],
])
def test_a_missing_loss_input_is_refused_before_the_pass_is_queued(server, model, arrival, loss_fn, inputs, missing):
    """Catches all-ones SFT masks, zero RL inputs, and selecting SFT from a policy request's fields."""
    response = _post(server, arrival, model, inputs, loss_fn)
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert "datum 0" in error and loss_fn in error, error
    assert all(name in error for name in missing), error
    assert "request_id" not in response.json()


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_cross_entropy_requires_targets_even_when_weights_are_present(server, model, arrival):
    """The input tokens do not authorize inferring the target the caller omitted."""
    if arrival == "json":
        body = json_body(model, "cross_entropy")
        del body["forward_backward_input"]["data"][0]["loss_fn_inputs"]["target_tokens"]
        response = server.post("/api/v1/forward_backward", body)
    else:
        body = pb.ForwardBackwardRequest.FromString(proto_body(model, TOKENS))
        del body.data[0].loss_fn_inputs["target_tokens"]
        response = server.post_raw("/api/v1/forward_backward", body.SerializeToString(), PROTO)
    assert response.status_code == 400, response.text
    assert "datum 0" in response.json()["error"] and "target_tokens" in response.json()["error"]


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_a_later_bad_datum_queues_no_pass_and_reserves_no_sequence(server, service_client, arrival):
    """A first-datum-only check accepts the bad row; validation after queueing consumes seq_id 0."""
    model = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id
    if arrival == "json":
        valid = {**json_body(model, "cross_entropy"), "seq_id": 0}
        invalid = copy.deepcopy(valid)
        invalid["forward_backward_input"]["data"].append(copy.deepcopy(invalid["forward_backward_input"]["data"][0]))
        del invalid["forward_backward_input"]["data"][1]["loss_fn_inputs"]["weights"]
        response = server.post("/api/v1/forward_backward", invalid)
    else:
        valid = proto_body(model, TOKENS, seq_id=0)
        invalid = pb.ForwardBackwardRequest.FromString(valid)
        invalid.data.add().CopyFrom(invalid.data[0])
        del invalid.data[1].loss_fn_inputs["weights"]
        response = server.post_raw("/api/v1/forward_backward", invalid.SerializeToString(), PROTO)
    assert response.status_code == 400, response.text
    assert "datum 1" in response.json()["error"] and "weights" in response.json()["error"]
    submitted = (server.post("/api/v1/forward_backward", valid) if arrival == "json"
                 else server.post_raw("/api/v1/forward_backward", valid, PROTO))
    assert submitted.status_code == 200, submitted.text
    result = _retrieve(server, submitted.json()["request_id"])
    assert len(result.json()["loss_fn_outputs"]) == 1, result.text


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_forward_only_logprob_requests_still_need_no_training_weights(server, model, arrival):
    """The backward-only requirement must not change a forward-only request on either endpoint."""
    if arrival == "json":
        body = json_body(model, "cross_entropy")["forward_backward_input"]
        del body["data"][0]["loss_fn_inputs"]["weights"]
        response = server.post("/api/v1/forward", {"model_id": model, "forward_input": body})
    else:
        body = pb.ForwardBackwardRequest.FromString(proto_body(model, TOKENS, seq_id=1, forward_only=True))
        del body.data[0].loss_fn_inputs["weights"]
        response = server.post_raw("/api/v1/forward_backward", body.SerializeToString(), PROTO)
    assert response.status_code == 200, response.text
    _retrieve(server, response.json()["request_id"])


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("loss_fn", ["cross_entropy", "importance_sampling", "ppo", "cispo", "gspo"])
def test_present_zero_loss_inputs_are_not_treated_as_missing(server, model, arrival, loss_fn):
    """A zero weight or advantage is a caller's valid mask, not a missing field."""
    inputs = ({"weights": [0.0] * N} if loss_fn == "cross_entropy"
              else {"logprobs": [0.0] * N, "advantages": [0.0] * N})
    response = _post(server, arrival, model, inputs, loss_fn)
    assert response.status_code == 200, response.text
    _retrieve(server, response.json()["request_id"])
