"""Loss configuration keeps numbers as numbers; the HTTP refusal of a bool is in tests/conformance/test_loss_fns.py."""
import pytest

from tinkercloud.training.core import loss_registry
from tinkercloud.training.models.requests import ForwardBackwardInput, ForwardInput


@pytest.mark.parametrize("model", [ForwardInput, ForwardBackwardInput])
@pytest.mark.parametrize("value", [1.0, 1])
def test_numeric_loss_config_values_are_still_accepted(model, value):
    request = model.model_validate({
        "data": [], "loss_fn": "ppo", "loss_fn_config": {"clip_high_threshold": value},
    })
    loss_registry.validate(request.loss_fn, request.loss_fn_config)
    assert request.loss_fn_config == {"clip_high_threshold": 1.0}
