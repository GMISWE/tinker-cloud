"""SamplingParams defaults: a body that leaves out temperature, top_p or top_k samples as the SDK would."""
import pytest
import tinker.types as tinker_types

from tinkercloud.training.models.requests import SamplingParams


@pytest.mark.parametrize("field", ["temperature", "top_p", "top_k"])
def test_a_field_left_out_takes_the_sdks_default(field):
    """The server defaulted to temperature 0.7, top_p 0.9 and top_k 50, where the SDK's SamplingParams has 1, 1
    and -1: a client that builds the body itself and leaves a field out sampled from a narrower distribution than
    the SDK documents, and every SDK call passed because the SDK always sends all three."""
    assert getattr(SamplingParams(max_tokens=1), field) == tinker_types.SamplingParams.model_fields[field].default
