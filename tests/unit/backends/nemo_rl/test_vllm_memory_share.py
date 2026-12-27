"""vLLM's share of the GPU memory: a setting, 0.6 when unset."""
import pytest

from tinkercloud.training.backends.nemo_rl import builder as builder_module
from tinkercloud.training.backends.nemo_rl.config import NemoRLConfig

VARIABLE = "NEMORL_VLLM_GPU_MEMORY_UTILIZATION"
LLAMA = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 131072}


@pytest.mark.parametrize("environ, share", [({}, 0.6), ({VARIABLE: "0.5"}, 0.5), ({VARIABLE: "1"}, 1.0)])
def test_the_variable_sets_vllms_share(monkeypatch, environ, share):
    """Catches a setting that is read and never reaches vLLM, and a changed default."""
    monkeypatch.setattr(builder_module, "read_raw_hf_config", lambda base_model: LLAMA)
    config, _ = builder_module.NemoRLArgumentBuilder(config=NemoRLConfig.from_env(environ=environ)).build_args(
        base_model="org/model", num_gpus=2)
    assert config["policy"]["generation"]["vllm_cfg"]["gpu_memory_utilization"] == share


@pytest.mark.parametrize("value", ["0", "-0.1", "1.01", "nan"])
def test_a_share_that_is_none_is_refused_at_startup(value):
    """Catches a percentage or a zero that only vLLM refuses, after the trainer has loaded its weights."""
    with pytest.raises(ValueError, match="vllm_gpu_memory_utilization"):
        NemoRLConfig.from_env(environ={VARIABLE: value})
