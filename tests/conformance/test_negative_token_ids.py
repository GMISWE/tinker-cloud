"""A negative token id is refused with 422 when it is posted, in a datum's model_input (JSON and proto
arrivals) and in a sampling prompt. No vocabulary has one. Before this the request was queued: the fake
trained and sampled on it, a torch embedding raises IndexError on it in the task, and MLX counted it from the
end of the vocabulary (#363)."""
import numpy as np
import pytest
import tinker
from tinker import types

from tinkercloud.training.proto import tinker_public_pb2 as pb

from .test_proto_wire import PROTO

TOKENS = [3, -1, 5, 6]
N = len(TOKENS) - 1


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()


def _batch(tokens):
    return {"data": [{"model_input": {"chunks": [{"type": "encoded_text", "tokens": tokens}]}, "loss_fn_inputs": {
        "weights": {"data": [1.0] * N, "dtype": "float32", "shape": [N]},
        "target_tokens": {"data": [4, 5, 6], "dtype": "int64", "shape": [N]}}}], "loss_fn": "cross_entropy"}


def _negative_ids(r):
    return {e["type"] for e in r.json()["detail"]} == {"greater_than_equal"} and r.json()["detail"][0]["input"] == -1


@pytest.mark.parametrize("route,key", [("forward_backward", "forward_backward_input"), ("forward", "forward_input")])
def test_a_negative_model_input_token_in_a_json_body_is_422(server, model, route, key):
    """A check in one route's handler alone passes the other."""
    r = server.post(f"/api/v1/{route}", {"model_id": model.model_id, key: _batch(TOKENS[:-1])})
    assert r.status_code == 422, (r.status_code, r.text)
    assert _negative_ids(r), r.text


def test_a_negative_model_input_token_in_a_proto_body_is_422(server, model):
    """The proto wire carries tokens as int32, so -1 arrives there too: a check on the JSON arrival alone
    passes it."""
    message = pb.ForwardBackwardRequest(model_id=model.model_id, loss_fn="cross_entropy")
    datum = message.data.add()
    datum.model_input.add().encoded_text.tokens = np.asarray(TOKENS[:-1], dtype=np.int32).tobytes()
    datum.loss_fn_inputs["target_tokens"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_INT64, shape=[N], dense=np.asarray([4, 5, 6], dtype=np.int64).tobytes()))
    datum.loss_fn_inputs["weights"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_FLOAT32, shape=[N], dense=np.ones(N, dtype=np.float32).tobytes()))
    r = server.post_raw("/api/v1/forward_backward", message.SerializeToString(), PROTO)
    assert r.status_code == 422, (r.status_code, r.text)
    assert _negative_ids(r), r.text


def test_a_negative_prompt_token_is_refused(model):
    """The sampler took the prompt and sampled from it."""
    sampler = model.save_weights_and_get_sampling_client("negative-ids").result()
    with pytest.raises(tinker.APIStatusError) as refused:
        sampler.sample(types.ModelInput.from_ints([3, -1]), 1, types.SamplingParams(max_tokens=2)).result()
    assert refused.value.status_code == 422, refused.value.body


def test_a_non_negative_model_input_token_is_accepted(server, model):
    """The control: id 0 trains (a bound of gt=0 refuses it)."""
    r = server.post("/api/v1/forward_backward", {"model_id": model.model_id,
                                                  "forward_backward_input": _batch([0, 4, 5])})
    assert r.status_code == 200, (r.status_code, r.text)
