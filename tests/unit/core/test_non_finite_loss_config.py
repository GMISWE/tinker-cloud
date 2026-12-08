"""A `loss_fn_config` number that is inf or NaN is refused where the API validates the loss. An
infinite `clip_high_threshold` passed the range check (1 <= inf) and came back as a metric."""
import math

import pytest

from tinkercloud.training.core import loss_registry
from tinkercloud.training.models.requests import ForwardBackwardRequest
from tinkercloud.training.proto import tinker_public_pb2 as pb
from tinkercloud.training.proto.request_conv import parse_forward_backward_request


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("loss_fn, key", [("ppo", "clip_high_threshold"), ("cispo", "clip_low_threshold"), ("dro", "beta")])
def test_a_non_finite_config_number_is_refused_by_key(loss_fn, key, value):
    """`dro` has no range check: a refusal that lives in the clip range's check passes its `beta`."""
    with pytest.raises(ValueError, match=rf"loss_fn_config\['{key}'\] must be finite"):
        loss_registry.validate(loss_fn, {key: value})


@pytest.mark.parametrize("arrival", ["json", "proto"])
def test_the_number_reaches_the_check_on_both_arrivals(arrival):
    """A body's inf must still be inf when the registry reads it: a request model that dropped or
    refused it would move the refusal, and its status, somewhere else."""
    if arrival == "json":
        body = '{"model_id": "m", "forward_backward_input": {"data": [], "loss_fn": "ppo", "loss_fn_config": {"clip_high_threshold": Infinity}}}'
        request = ForwardBackwardRequest.model_validate_json(body)
    else:
        message = pb.ForwardBackwardRequest(model_id="m", loss_fn="ppo")
        message.loss_fn_config_v2["clip_high_threshold"].number = math.inf
        request = ForwardBackwardRequest.model_validate(parse_forward_backward_request(message.SerializeToString())[0])
    batch = request.forward_backward_input
    with pytest.raises(ValueError, match="clip_high_threshold.*must be finite"):
        loss_registry.validate(batch.loss_fn, batch.loss_fn_config)


def test_finite_config_numbers_still_pass():
    loss_registry.validate("ppo", {"clip_low_threshold": 0.0, "clip_high_threshold": 1e30})
