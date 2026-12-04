"""Sampling parameter validation at the request boundary."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import ASampleRequest


def test_non_object_sampling_params_are_validation_errors():
    """A validator that reads sampling_params as a dict before Pydantic checks its type raises AttributeError,
    which reaches the client as a 500 instead of a 422."""
    with pytest.raises(ValidationError, match="sampling_params") as exc:
        ASampleRequest.model_validate({"prompt": {"tokens": [1, 2]}, "sampling_params": []})
    assert exc.value.errors()[0]["input"] == []
