"""NaN in a datum's `logprobs`, `advantages` or `weights`, and inf in its `advantages` or `weights`, is
refused by field on both arrivals: a JSON body carries its values as a list, a proto body as an array.
No loss can guard against NaN (a clamp keeps it), and an infinite advantage or weight makes the loss
infinite. -inf in `logprobs` is accepted: a sampler returns it for a token whose logprob was not finite.
A JSON value that is not a number is refused in the same inputs."""
import json
import math

import numpy as np
import pytest

from tinkercloud.training.models.requests import (
    INF_REFUSED_INPUTS, NAN_REFUSED_INPUTS, ForwardBackwardRequest, refuse_non_finite_inputs,
)
from tinkercloud.training.proto import tinker_public_pb2 as pb
from tinkercloud.training.proto.request_conv import parse_forward_backward_request

N = 3
ARRIVALS = ["json", "proto"]


def _datums(arrival: str, inputs: dict, count: int = 2):
    """`count` datums of a forward_backward body, each with the float32 `inputs`, as they arrive."""
    if arrival == "json":
        datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]},
                 "loss_fn_inputs": {name: {"data": values, "dtype": "float32", "shape": [N]}
                                    for name, values in inputs.items()}}
        body = json.dumps({"model_id": "m", "forward_backward_input": {"data": [datum] * count, "loss_fn": "ppo"}})
        return ForwardBackwardRequest.model_validate_json(body).forward_backward_input.data
    message = pb.ForwardBackwardRequest(model_id="m", loss_fn="ppo")
    for _ in range(count):
        datum = message.data.add()
        datum.model_input.add().encoded_text.tokens = np.asarray([1, 2, 3], dtype=np.int32).tobytes()
        for name, values in inputs.items():
            datum.loss_fn_inputs[name].CopyFrom(pb.Tensor(
                dtype=pb.DTYPE_FLOAT32, shape=[N], dense=np.asarray(values, dtype=np.float32).tobytes()))
    request, _ = parse_forward_backward_request(message.SerializeToString())
    data = ForwardBackwardRequest.model_validate(request).forward_backward_input.data
    assert isinstance(data[0].loss_fn_inputs[next(iter(inputs))].values, np.ndarray), \
        "the proto body's tensors are lists again: this test no longer covers two arrivals"
    return data


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("name", NAN_REFUSED_INPUTS)
def test_nan_in_a_loss_input_is_refused_by_field(arrival, name):
    """A check that reads lists only passes the proto arrival, and one written for arrays fails on a list."""
    inputs = {"advantages": [0.0, 1.0, 0.0], name: [0.5, math.nan, 0.5]}
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['{name}'\] of datum 0 holds NaN"):
        refuse_non_finite_inputs(_datums(arrival, inputs))


@pytest.mark.parametrize("arrival", ARRIVALS)
@pytest.mark.parametrize("name", INF_REFUSED_INPUTS)
@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_inf_in_an_advantage_or_a_weight_is_refused_by_field(arrival, name, value):
    """A check for NaN alone queues it: the pass's loss is inf, and its gradients fail the next optim_step."""
    inputs = {"advantages": [0.0, 1.0, 0.0], name: [0.5, value, 0.5]}
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['{name}'\] of datum 0 holds a value that is inf as float32"):
        refuse_non_finite_inputs(_datums(arrival, inputs))


@pytest.mark.parametrize("name", INF_REFUSED_INPUTS)
def test_a_json_value_past_float32_is_refused(name):
    """A check for inf alone passes 1e39, a finite JSON number that the backends' float32 reads as inf."""
    inputs = {"advantages": [0.0, 1.0, 0.0], name: [0.5, -1e39, 0.5]}
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['{name}'\] of datum 0 holds a value that is inf as float32"):
        refuse_non_finite_inputs(_datums("json", inputs))


@pytest.mark.parametrize("name", NAN_REFUSED_INPUTS)
@pytest.mark.parametrize("value,kind", [(None, "NoneType"), ("nan", "str"), ([0.5], "list")])
def test_a_json_value_that_is_not_a_number_is_refused_by_field(name, value, kind):
    """A check for NaN and inf alone passes null, which miles trained on as a logprob of 0.0, and "nan", which it
    read as NaN. The value comes last: a check that stops at the first number passes it."""
    inputs = {"advantages": [0.0, 1.0, 0.0], name: [0.5, 1.0, value]}
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['{name}'\] of datum 0 holds a {kind}, not a number"):
        refuse_non_finite_inputs(_datums("json", inputs))


def test_json_integers_and_bools_are_numbers():
    """A check for float alone turns away the 0 and 1 of a weight, and a mask sent as true and false."""
    refuse_non_finite_inputs(_datums("json", {"logprobs": [-1, 0, -0.5], "advantages": [1, 0, -1],
                                              "weights": [True, False, 1]}))


@pytest.mark.parametrize("arrival", ARRIVALS)
def test_minus_inf_in_logprobs_and_finite_extremes_are_accepted(arrival):
    """A refusal of every value that is not finite turns away the sampler's own -inf."""
    refuse_non_finite_inputs(_datums(arrival, {"logprobs": [-math.inf, -1e30, -0.5], "advantages": [0.0, -1.0, 3e38],
                                        "weights": [1e30, 0.0, -1.0]}))
