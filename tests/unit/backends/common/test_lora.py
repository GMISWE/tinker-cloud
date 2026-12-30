"""The LoRA alpha a create asked for: 0 is a value, and only a missing alpha becomes the rank."""
from tinkercloud.training.backends.common.lora import lora_alpha


def test_alpha_zero_is_kept_and_a_missing_alpha_is_the_rank():
    """Catches `alpha or rank`: 0 is falsy, so a create that asked for alpha 0 trained at the rank."""
    assert lora_alpha({"rank": 16, "alpha": 0}, 16) == 0
    assert lora_alpha({"rank": 16, "alpha": None}, 16) == 16
    assert lora_alpha({"rank": 16}, 16) == 16
    assert lora_alpha({"rank": 16, "alpha": 32}, 16) == 32
