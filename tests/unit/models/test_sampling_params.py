"""Sampling parameter validation at the request boundary."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import ASampleRequest, SampleRequest


def test_non_object_sampling_params_are_validation_errors():
    """A validator that reads sampling_params as a dict before Pydantic checks its type raises AttributeError,
    which reaches the client as a 500 instead of a 422."""
    with pytest.raises(ValidationError, match="sampling_params") as exc:
        ASampleRequest.model_validate({"prompt": {"tokens": [1, 2]}, "sampling_params": []})
    assert exc.value.errors()[0]["input"] == []


@pytest.mark.parametrize("seed", [-1, 2**64])
@pytest.mark.parametrize("request_model,prompt", [(ASampleRequest, {"prompt": {"tokens": [1, 2]}}),
                                                  (SampleRequest, {"prompts": [[1, 2]]})])
def test_a_seed_outside_uint64_is_a_validation_error(request_model, prompt, seed):
    """A JSON seed was unbounded while the proto wire's is a uint64: mlx's mx.random.seed raised TypeError on -1
    and on 2**64 in the task, after the sample was queued."""
    with pytest.raises(ValidationError) as exc:
        request_model.model_validate({**prompt, "sampling_params": {"max_tokens": 1, "seed": seed}})
    assert [e["loc"][-1] for e in exc.value.errors()] == ["seed"]


@pytest.mark.parametrize("seed", [0, 2**64 - 1])
def test_a_seed_at_either_end_of_uint64_is_accepted(seed):
    """A bound of `> 0` or `< 2**64 - 1` refuses a seed the proto wire carries."""
    request = ASampleRequest.model_validate({"prompt": {"tokens": [1, 2]}, "sampling_params": {"max_tokens": 1, "seed": seed}})
    assert request.sampling_params is not None and request.sampling_params.seed == seed
