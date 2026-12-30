"""A create with LoRA alpha 0 is refused: the adapter's scale would be 0 and it could not learn."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import CreateModelRequest

CREATE = {"session_id": "s", "model_seq_id": 0, "base_model": "fake/tiny"}


def test_a_create_with_lora_alpha_zero_is_refused():
    """Catches ge=0 on LoraConfig.alpha: a create with alpha 0 was accepted, and the backends then trained
    at the rank or, with the scale kept at 0, returned the same loss and a gradient norm of 0."""
    with pytest.raises(ValidationError) as refused:
        CreateModelRequest.model_validate({**CREATE, "lora_config": {"rank": 8, "alpha": 0}})
    assert any(error["loc"][-1] == "alpha" for error in refused.value.errors())
    CreateModelRequest.model_validate({**CREATE, "lora_config": {"rank": 8}})
    CreateModelRequest.model_validate({**CREATE, "lora_config": {"rank": 8, "alpha": 16}})
