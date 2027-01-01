"""Numbers no loss can train on are refused with 400 when the request is posted, on the JSON and on the
proto arrival: NaN (or a JSON value that is not a number) in a datum's `logprobs`, `advantages` or `weights`, inf in
its `advantages` or `weights`, and a `loss_fn_config` number that is inf or NaN. Before this the request was
queued and its future failed, or returned NaN metrics.
A body the request model refuses is 422 when it holds NaN or Infinity, as when it does not."""
import json
import math

import numpy as np
import pytest

from tinkercloud.training.models.requests import INF_REFUSED_INPUTS, NAN_REFUSED_INPUTS
from tinkercloud.training.proto import tinker_public_pb2 as pb

from .test_proto_wire import PROTO

TOKENS = [3, 4, 5, 6]
N = len(TOKENS) - 1
ARRIVALS = ["json", "proto"]


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2).model_id


def _post(server, arrival: str, model_id: str, inputs: dict, loss_fn: str, loss_fn_config: dict | None = None):
    """POST one forward_backward datum with the float32 `inputs` beside its target tokens."""
    if arrival == "json":
        loss_fn_inputs = {name: {"data": values, "dtype": "float32", "shape": [N]} for name, values in inputs.items()}
        loss_fn_inputs["target_tokens"] = {"data": TOKENS[1:], "dtype": "int64", "shape": [N]}
        batch = {"data": [{"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS[:-1]}]},
                           "loss_fn_inputs": loss_fn_inputs}], "loss_fn": loss_fn}
        if loss_fn_config is not None:
            batch["loss_fn_config"] = loss_fn_config
        # Python's encoder writes NaN and Infinity as bare words, which the server's parser reads; `requests`
        # refuses to encode them, so the body is encoded here
        body = json.dumps({"model_id": model_id, "forward_backward_input": batch})
        return server.post_raw("/api/v1/forward_backward", body.encode(), {"Content-Type": "application/json"})
    message = pb.ForwardBackwardRequest(model_id=model_id, loss_fn=loss_fn)
    for key, value in (loss_fn_config or {}).items():
        message.loss_fn_config_v2[key].number = value
    datum = message.data.add()
    datum.model_input.add().encoded_text.tokens = np.asarray(TOKENS[:-1], dtype=np.int32).tobytes()
    datum.loss_fn_inputs["target_tokens"].CopyFrom(pb.Tensor(
        dtype=pb.DTYPE_INT64, shape=[N], dense=np.asarray(TOKENS[1:], dtype=np.int64).tobytes()))
    for name, values in inputs.items():
        datum.loss_fn_inputs[name].CopyFrom(pb.Tensor(
            dtype=pb.DTYPE_FLOAT32, shape=[N], dense=np.asarray(values, dtype=np.float32).tobytes()))
    return server.post_raw("/api/v1/forward_backward", message.SerializeToString(), PROTO)


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("name", NAN_REFUSED_INPUTS)
def test_nan_in_a_loss_input_is_400_naming_the_field(server, model, arrival, name):
    """A check inside the request model answers 422, the status of a malformed body; a check the route
    does not call queues the request."""
    loss_fn = "cross_entropy" if name == "weights" else "importance_sampling"
    inputs = {"weights": [1.0] * N} if name == "weights" else {"logprobs": [-0.5] * N, "advantages": [1.0] * N}
    r = _post(server, arrival, model, {**inputs, name: [0.5, math.nan, 0.5]}, loss_fn)
    assert r.status_code == 400, (r.status_code, r.text)
    assert f"loss_fn_inputs['{name}']" in r.json()["error"] and "NaN" in r.json()["error"]


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("name", INF_REFUSED_INPUTS)
@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_inf_in_an_advantage_or_a_weight_is_400_naming_the_field(server, model, arrival, name, value):
    """The route checked for NaN alone and queued it; the fake backend reads neither input, so its future
    succeeded here, while a real backend's loss was inf and its gradients failed the next optim_step."""
    loss_fn = "cross_entropy" if name == "weights" else "importance_sampling"
    inputs = {"weights": [1.0] * N} if name == "weights" else {"logprobs": [-0.5] * N, "advantages": [1.0] * N}
    r = _post(server, arrival, model, {**inputs, name: [0.5, value, 0.5]}, loss_fn)
    assert r.status_code == 400, (r.status_code, r.text)
    assert f"loss_fn_inputs['{name}'] of datum 0 holds a value that is inf as float32" in r.json()["error"]


@pytest.mark.parametrize("name", NAN_REFUSED_INPUTS)
@pytest.mark.parametrize("value,kind", [(None, "NoneType"), ("nan", "str")])
def test_a_json_value_that_is_not_a_number_is_400_naming_the_field(server, model, name, value, kind):
    """The route queued it: the fake backend reads none of these inputs, so its future succeeded here, while miles
    trained on a null logprob as 0.0."""
    loss_fn = "cross_entropy" if name == "weights" else "importance_sampling"
    inputs = {"weights": [1.0] * N} if name == "weights" else {"logprobs": [-0.5] * N, "advantages": [1.0] * N}
    r = _post(server, "json", model, {**inputs, name: [0.5, value, 0.5]}, loss_fn)
    assert r.status_code == 400, (r.status_code, r.text)
    assert f"loss_fn_inputs['{name}'] of datum 0 holds a {kind}, not a number" in r.json()["error"]


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_minus_inf_in_logprobs_is_accepted(server, model, arrival):
    """-inf is what a sampler returns for a token whose logprob was not finite: a refusal of every value
    that is not finite turns a sampled batch away."""
    r = _post(server, arrival, model, {"logprobs": [-math.inf, -0.5, -0.5], "advantages": [0.0, 1.0, 1.0]},
              "importance_sampling")
    assert r.status_code == 200, (r.status_code, r.text)


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_a_non_finite_loss_config_number_is_400_naming_the_key(server, model, arrival, value):
    """An infinite upper threshold passed the range check and came back as a metric."""
    r = _post(server, arrival, model, {"logprobs": [-0.5] * N, "advantages": [1.0] * N}, "ppo",
              {"clip_high_threshold": value})
    assert r.status_code == 400, (r.status_code, r.text)
    assert "loss_fn_config['clip_high_threshold'] must be finite" in r.json()["error"]


@pytest.mark.parametrize("body,errors", [
    # Catches an echo that cannot write NaN: the refused value itself is NaN
    ('{"model_id": "MODEL", "adam_params": {"learning_rate": 1e-3, "grad_clip_norm": NaN}}',
     [(["body", "adam_params", "grad_clip_norm"], "finite_number", "nan")]),
    # Catches an echo that converts the top level alone: the refused value is the body, for its missing
    # model_id, and it holds Infinity two levels down in optimizer_params, which no finite check reads
    ('{"optimizer_params": {"type": "dimuon", "learning_rate": Infinity}}',
     [(["body", "model_id"], "missing", {"optimizer_params": {"type": "dimuon", "learning_rate": "inf"}})]),
])
def test_a_body_refused_for_a_field_is_422_naming_it_when_it_holds_a_non_finite_number(server, model, body, errors):
    """FastAPI's 422 echoes the input it refused; JSON has no NaN or Infinity, so the echo raised and the client
    was answered 500. The echo writes each such number as its name."""
    r = server.post_raw("/api/v1/optim_step", body.replace("MODEL", model).encode(), {"Content-Type": "application/json"})
    assert r.status_code == 422, (r.status_code, r.text)
    assert [(e["loc"], e["type"], e["input"]) for e in r.json()["detail"]] == errors, r.text
