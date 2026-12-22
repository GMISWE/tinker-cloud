"""The generation config the builder writes, against the installed NeMo RL's required keys."""
import pytest

from tinkercloud.training.backends.nemo_rl import builder as mod
from tinkercloud.training.backends.nemo_rl.config import NemoRLConfig


@pytest.mark.parametrize("megatron", [False, True])
def test_generation_config_carries_every_key_nemo_rl_requires(megatron, monkeypatch):
    # Catches a NeMo RL that adds a required generation key: create_model fails in VllmGeneration with
    # "Missing required keys in VllmConfig" (seen for val_temperature, val_top_p and val_top_k), and the
    # policy-key test does not see it, because NeMo RL's SFT exemplar has no generation section.
    config_module = pytest.importorskip("nemo_rl.models.generation.vllm.config")
    monkeypatch.setattr(mod, "read_raw_hf_config", lambda base_model: {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "max_position_embeddings": 32768,
    })
    cfg = NemoRLConfig.from_env({"megatron": megatron}, environ={})
    config_dict, _ = mod.NemoRLArgumentBuilder(config=cfg).build_args(
        base_model="Qwen/Qwen2.5-0.5B-Instruct", num_gpus=2,
    )
    generation = config_dict["policy"]["generation"]
    missing = sorted(set(config_module.VllmConfig.__required_keys__) - set(generation))
    assert not missing, f"generation keys NeMo RL requires and the builder does not write: {missing}"
