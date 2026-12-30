"""A `target_tokens` value that is not a token id is refused with 400 when the request is posted, on the JSON and on
the proto arrival. Before this the pass was queued: the fake backend reads no target, so its future succeeded here,
while verl's and automodel's converters read 2.5 as token 2 and -4 as an index outside the logits."""
import json

import numpy as np
import pytest

from tinkercloud.training.proto import tinker_public_pb2 as pb

from .test_proto_wire import PROTO

TOKENS = [3, 4, 5]


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id


def _post_json(server, model_id: str, targets: list, path: str = "forward_backward"):
    datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS}]},
             "loss_fn_inputs": {"target_tokens": {"data": targets, "dtype": "int64", "shape": [len(targets)]},
                                "weights": {"data": [1.0] * len(targets), "dtype": "float32", "shape": [len(targets)]}}}
    key = "forward_backward_input" if path == "forward_backward" else "forward_input"
    body = json.dumps({"model_id": model_id, key: {"data": [datum], "loss_fn": "cross_entropy"}})
    return server.post_raw(f"/api/v1/{path}", body.encode(), {"Content-Type": "application/json"})


def _post_proto(server, model_id: str, targets: np.ndarray, dtype: int):
    message = pb.ForwardBackwardRequest(model_id=model_id, loss_fn="cross_entropy")
    datum = message.data.add()
    datum.model_input.add().encoded_text.tokens = np.asarray(TOKENS, dtype=np.int32).tobytes()
    datum.loss_fn_inputs["target_tokens"].CopyFrom(pb.Tensor(dtype=dtype, shape=[len(targets)], dense=targets.tobytes()))
    datum.loss_fn_inputs["weights"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_FLOAT32, shape=[len(targets)], dense=np.ones(len(targets), dtype=np.float32).tobytes()))
    return server.post_raw("/api/v1/forward_backward", message.SerializeToString(), PROTO)


@pytest.mark.parametrize("path", ["forward_backward", "forward"])
@pytest.mark.parametrize("bad", [-4, 2.5, None])
def test_a_json_target_that_is_not_a_token_id_is_400_naming_it(server, model, path, bad):
    r = _post_json(server, model, [4, bad, 6], path)
    assert r.status_code == 400, (r.status_code, r.text)
    assert f"loss_fn_inputs['target_tokens'] of datum 0 holds {bad!r}, not a token id" in r.json()["error"]


@pytest.mark.parametrize("path", ["forward_backward", "forward"])
def test_a_json_null_target_does_not_mask_a_later_bad_value(server, model, path):
    """Returning None from _not_a_token_id to mean 'clean' returned 200 for null and stopped checking before -1."""
    r = _post_json(server, model, [None, -1], path)
    assert r.status_code == 400, (r.status_code, r.text)
    assert r.json()["error"] == "loss_fn_inputs['target_tokens'] of datum 0 holds None, not a token id (an int >= 0)"


@pytest.mark.parametrize("targets,dtype,named", [
    (np.asarray([4, -1, 6], dtype=np.int64), pb.DTYPE_INT64, "-1"),
    (np.asarray([4.0, 2.5, 6.0], dtype=np.float32), pb.DTYPE_FLOAT32, "'a float32 tensor'"),
])
def test_a_proto_target_that_is_not_a_token_id_is_400_naming_it(server, model, targets, dtype, named):
    r = _post_proto(server, model, targets, dtype)
    assert r.status_code == 400, (r.status_code, r.text)
    assert f"holds {named}, not a token id" in r.json()["error"]


def test_token_ids_from_0_up_are_accepted(server, model):
    r = _post_json(server, model, [0, 4, 6])
    assert r.status_code == 200, (r.status_code, r.text)
