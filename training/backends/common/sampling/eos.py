"""What a sample request's stop list means for EOS. Every engine's request builder reads it: vLLM's (automodel,
nemo_rl, verl), SGLang's (miles) and MLX's."""
from typing import Any, Mapping


def ignores_eos(sampling_params: Mapping[str, Any]) -> bool:
    """True for the SDK's empty stop list, stop=[]: the sample runs to max_tokens past EOS. stop=None, the default,
    keeps EOS, and so does a list of stop strings."""
    return sampling_params.get("stop") == []
