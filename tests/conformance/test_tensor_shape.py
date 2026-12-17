"""A loss input whose stated shape does not hold its values is refused with 400 when forward or
forward_backward is posted, on the JSON and the proto arrival. Before this the pass was queued: the fake
trained on it, and so did every backend but verl, whose converter refused it in the task."""
import numpy as np
import pytest

from tinkercloud.training.proto import tinker_public_pb2 as pb

from .test_proto_wire import PROTO

TOKENS = [3, 4, 5, 6]
N = len(TOKENS) - 1


@pytest.fixture(scope="module")
def model_id(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result().model_id


def _batch(weights_shape):
    return {"data": [{"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS[:-1]}]}, "loss_fn_inputs": {
        "weights": {"data": [1.0] * N, "dtype": "float32", "shape": weights_shape},
        "target_tokens": {"data": TOKENS[1:], "dtype": "int64", "shape": [N]}}}], "loss_fn": "cross_entropy"}


def _refused_shape(r, shape):
    return r.status_code == 400 and r.json()["error"].startswith(f"loss_fn_inputs['weights'] of datum 0: shape {shape}")


@pytest.mark.parametrize("shape", [[7], [-3]])
@pytest.mark.parametrize("route,key", [("forward_backward", "forward_backward_input"), ("forward", "forward_input")])
def test_a_json_loss_input_whose_shape_does_not_hold_its_values_is_400(server, model_id, route, key, shape):
    """A check in one route's handler alone passes the other."""
    r = server.post(f"/api/v1/{route}", {"model_id": model_id, key: _batch(shape)})
    assert _refused_shape(r, shape), (r.status_code, r.text)


def test_a_proto_loss_input_whose_shape_does_not_hold_its_values_is_400(server, model_id):
    """A proto tensor states its shape beside its dense bytes: a check on the JSON arrival alone passes it."""
    message = pb.ForwardBackwardRequest(model_id=model_id, loss_fn="cross_entropy")
    datum = message.data.add()
    datum.model_input.add().encoded_text.tokens = np.asarray(TOKENS[:-1], dtype=np.int32).tobytes()
    datum.loss_fn_inputs["target_tokens"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_INT64, shape=[N], dense=np.asarray(TOKENS[1:], dtype=np.int64).tobytes()))
    datum.loss_fn_inputs["weights"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_FLOAT32, shape=[7], dense=np.ones(N, dtype=np.float32).tobytes()))
    r = server.post_raw("/api/v1/forward_backward", message.SerializeToString(), PROTO)
    assert _refused_shape(r, [7]), (r.status_code, r.text)


def test_a_loss_input_whose_shape_holds_its_values_is_accepted(server, model_id):
    """The control: the body the SDK sends."""
    r = server.post("/api/v1/forward_backward", {"model_id": model_id, "forward_backward_input": _batch([N])})
    assert r.status_code == 200, (r.status_code, r.text)
