"""The Megatron worker's LoRA on an output layer tied to the embedding: trained where the adapter reaches the engine."""
import pytest

pytest.importorskip("nemo_rl")   # the builder asks NeMo RL whether the engine gets a model of its own

LORA16 = {"rank": 16, "alpha": None, "dropout": 0.0, "seed": None,
          "train_unembed": True, "train_mlp": True, "train_attn": True}
# config.json as Llama-3.2-1B writes it, the fields the builder reads
TIED = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 131072,
        "tie_word_embeddings": True}


def targets(monkeypatch, env: dict, raw: dict, lora: dict | None, parallelism=None, overrides=None) -> list:
    from tinkercloud.training.backends.nemo_rl import builder
    from tinkercloud.training.backends.nemo_rl.config import NemoRLConfig
    monkeypatch.setattr(builder, "read_raw_hf_config", lambda base_model: raw)
    config, _ = builder.NemoRLArgumentBuilder(overrides, NemoRLConfig.from_env(env, environ={})).build_args(
        base_model="meta-llama/Llama-3.2-1B", num_gpus=2, lora_config=lora, parallelism=parallelism)
    return config["policy"]["megatron_cfg"]["peft"]["target_modules"]


@pytest.mark.parametrize("env, raw, applied", [
    ({"megatron": True, "sampler": "megatron"}, TIED, True),
    ({"megatron": True}, TIED, False),   # vLLM gets merged weights, and a tied layer has none of its own
    # a model with experts samples on a second copy of the model
    ({"megatron": True, "sampler": "megatron"}, {**TIED, "num_experts": 128}, False),
])
def test_a_tied_unembedding_trains_only_when_the_engine_samples_on_the_trainer(monkeypatch, env, raw, applied):
    """Regression guarded: with sampler=megatron a tied model trained without the unembedding LoRA the SDK asked
    for, although the engine reads the trainer's own modules; and the reverse, an adapter trained where the
    engine never gets it."""
    assert ("output_layer" in targets(monkeypatch, env, raw, LORA16)) is applied


def test_a_split_context_leaves_a_tied_unembedding_untrained(monkeypatch):
    """Regression guarded: training that splits a context samples on a second copy of the model, which the
    adapter of a tied layer does not reach."""
    megatron_sampler = {"megatron": True, "sampler": "megatron"}
    assert "output_layer" not in targets(monkeypatch, megatron_sampler, TIED, LORA16, {"context_parallel": 2})
    assert "output_layer" in targets(monkeypatch, megatron_sampler, TIED, LORA16, {"context_parallel": 1})


def test_an_unembedding_only_lora_on_a_tied_model(monkeypatch):
    """Regression guarded: the refusal of a LoRA that trains only a tied unembedding outlives the case it is for."""
    only_unembed = {**LORA16, "train_attn": False, "train_mlp": False}
    assert targets(monkeypatch, {"megatron": True, "sampler": "megatron"}, TIED, only_unembed) == ["output_layer"]
    with pytest.raises(ValueError, match="trains only the unembedding"):
        targets(monkeypatch, {"megatron": True}, TIED, only_unembed)


@pytest.mark.parametrize("policy_override", [
    {"megatron_cfg": {"context_parallel_size": 2}},
    {"generation": {"mcore_generation_config": {"tensor_model_parallel_size": 2}}},
    {"generation": {"mcore_generation_config": {"transformer_impl": "inference_optimized"}}},
    {"generation": {"colocated": {"enabled": False}}},   # the engine's own GPUs, and so its own model
    {"generation": {"dynamo": True}},                    # prefill and decode engines of their own
    {"generation": {"backend": "vllm"}},
])
def test_an_override_that_gives_the_engine_its_own_model_leaves_a_tied_unembedding_untrained(monkeypatch, policy_override):
    """Regression guarded: the targets were named before the raw overrides were merged, so an override that makes
    NeMo RL sample on a second model left a tied unembedding training with an adapter the engine never gets."""
    megatron_sampler = {"megatron": True, "sampler": "megatron"}
    assert "output_layer" not in targets(monkeypatch, megatron_sampler, TIED, LORA16, overrides={"policy": policy_override})
    # an override that leaves the engine on the trainer's model keeps the adapter
    same = {"policy": {"generation": {"mcore_generation_config": {"tensor_model_parallel_size": 1}}}}
    assert "output_layer" in targets(monkeypatch, megatron_sampler, TIED, LORA16, overrides=same)


def test_an_override_names_the_targets_itself(monkeypatch):
    """Regression guarded: naming the targets after the merge writes over a raw override of them."""
    named = {"policy": {"megatron_cfg": {"peft": {"target_modules": ["linear_qkv"]}}}}
    assert targets(monkeypatch, {"megatron": True}, TIED, LORA16, overrides=named) == ["linear_qkv"]
    all_false = {**LORA16, "train_attn": False, "train_mlp": False, "train_unembed": False}
    with pytest.raises(ValueError, match="all false"):   # the override does not pass flags the server refuses
        targets(monkeypatch, {"megatron": True}, TIED, all_false, overrides=named)
    # an override that turns the adapter on for a create without a LoRA is not this builder's to name
    own = {"policy": {"megatron_cfg": {"peft": {"enabled": True, "target_modules": ["linear_qkv"]}}}}
    assert targets(monkeypatch, {"megatron": True}, TIED, None, overrides=own) == ["linear_qkv"]
