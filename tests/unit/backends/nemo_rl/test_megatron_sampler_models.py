"""The megatron sampler without a GPU, for what it serves beside a dense text model in batch-invariant mode: the
mode turned off, a vision-language checkpoint, Gated DeltaNet layers, a logprob chunk size, and the image a
text-only model refuses."""
import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.nemo_rl import builder as builder_module
from tinkercloud.training.backends.nemo_rl.config import NemoRLConfig
from tinkercloud.training.models.requests import Datum
from tests.datums import ce_datum

from .step_stand_ins import make_rig, run
from .test_megatron_sampler import DENSE, MOE, ON, policy_config

# The keys of Qwen3.5-9B's config.json that the builder reads: a vision tower, and Gated DeltaNet heads.
QWEN35 = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "vision_config": {"depth": 1},
          "text_config": {"max_position_embeddings": 32768, "layer_types": ["linear_attention", "full_attention"]}}
OFF = {**ON, "megatron_batch_invariant": False}
HYBRID_ENV = {"MAMBA_DETERMINISTIC", "CAUSAL_CONV1D_DETERMINISTIC", "TRITON_CACHE_AUTOTUNING"}


def datum_with(chunk):
    return Datum.model_validate({
        "model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}, chunk]},
        "loss_fn_inputs": {"target_tokens": {"data": [2, 3, 4]}, "weights": {"data": [1.0, 1.0, 1.0]}}})


IMAGE = {"type": "image", "data": "AAAA", "format": "png", "expected_tokens": 4}
IMAGE_POINTER = {"type": "image_asset_pointer", "location": "s3://bucket/key", "format": "png", "expected_tokens": 4}
UNTYPED_POINTER = {"location": "s3://bucket/key", "format": "png", "expected_tokens": 4}   # a client that drops defaults


def test_the_mode_is_on_unless_the_operator_turns_it_off(monkeypatch):
    """Catches a default that leaves the trainer on its own kernels, which breaks bit equality, and an off switch
    that still writes a batch-invariant key: the operator would measure the mode against itself."""
    assert NemoRLConfig.from_env(ON, environ={}).megatron_batch_invariant is True
    off = NemoRLConfig.from_env(ON, environ={"NEMORL_MEGATRON_BATCH_INVARIANT": "false"})
    assert off.megatron_batch_invariant is False
    with_mode = policy_config(monkeypatch, DENSE, ON)["megatron_cfg"]
    without = policy_config(monkeypatch, DENSE, OFF)["megatron_cfg"]
    assert with_mode["batch_invariant_mode"] is True and with_mode["env_vars"]["CUBLASLT_WORKSPACE_SIZE"] == "0"
    assert not [key for key in without if key.startswith("batch_invariant")]
    assert "CUBLASLT_WORKSPACE_SIZE" not in without["env_vars"]
    # the rest of the config does not depend on the mode
    assert {k: v for k, v in with_mode.items() if not k.startswith("batch_invariant") and k != "env_vars"} == \
        {k: v for k, v in without.items() if k != "env_vars"}


def test_a_vision_language_checkpoint_builds_its_language_model_alone(monkeypatch):
    """Catches a vision tower built beside an engine that takes no image, and the override written for a text
    model or for the vLLM sampler, whose model takes images."""
    assert policy_config(monkeypatch, QWEN35, ON)["hf_config_overrides"] == {"text_only": True}
    assert builder_module.builds_language_model_alone(policy_config(monkeypatch, QWEN35, ON))
    # an operator's override of another key merges into the same dict
    builder = builder_module.NemoRLArgumentBuilder(overrides={"policy": {"hf_config_overrides": {"rope_scaling": None}}},
                                                   config=NemoRLConfig.from_env(ON, environ={}))
    merged = builder.build_args(base_model="org/model", num_gpus=2)[0]["policy"]
    assert merged["hf_config_overrides"] == {"text_only": True, "rope_scaling": None}
    assert builder_module.builds_language_model_alone(merged)
    assert not builder_module.builds_language_model_alone(policy_config(monkeypatch, DENSE, ON))
    # an override of the key itself would build another model than the batching and the image refusal assume
    monkeypatch.setattr(builder_module, "read_raw_hf_config", lambda base_model: QWEN35)
    for sampler, text_only in ((ON, False), ({"megatron": True}, True), ({"megatron": True}, 1)):
        with pytest.raises(ValueError, match="text_only is the sampler's to set"):
            builder_module.NemoRLArgumentBuilder(
                overrides={"policy": {"hf_config_overrides": {"text_only": text_only}}},
                config=NemoRLConfig.from_env(sampler, environ={})).build_args(base_model="org/model", num_gpus=2)
    assert "hf_config_overrides" not in policy_config(monkeypatch, DENSE, ON)
    assert "hf_config_overrides" not in policy_config(monkeypatch, QWEN35, {"megatron": True})
    # a model without images takes the token budget of a text model; one that takes images keeps the static path
    assert policy_config(monkeypatch, QWEN35, ON)["dynamic_batching"]["train_mb_tokens"] == 8192
    assert policy_config(monkeypatch, QWEN35, {"megatron": True})["dynamic_batching"]["enabled"] is False


@pytest.mark.parametrize("settings, chunked_prefill", [(ON, True), (OFF, False)])
def test_gated_delta_net_layers_get_256_slots_and_chunked_prefill_in_the_mode_only(monkeypatch, settings, chunked_prefill):
    """Catches a text model's 1024 slots kept for an engine that holds a recurrent state for each, chunked prefill
    left on outside the mode, where the layer refuses it, and these settings written for a model without such
    layers."""
    policy = policy_config(monkeypatch, QWEN35, settings)
    engine = policy["generation"]["mcore_generation_config"]
    assert (engine["max_requests"], engine["enable_chunked_prefill"]) == (256, chunked_prefill)
    # the kernels' deterministic variants, with the mode alone
    assert HYBRID_ENV & set(policy["megatron_cfg"]["env_vars"]) == (HYBRID_ENV if chunked_prefill else set())
    with pytest.raises(ValueError, match="Gated DeltaNet layers on a dense model only"):   # no run covered experts
        policy_config(monkeypatch, {**MOE, "layer_types": ["linear_attention"]}, settings)
    dense = policy_config(monkeypatch, DENSE, settings)
    assert (dense["generation"]["mcore_generation_config"]["max_requests"],
            dense["generation"]["mcore_generation_config"]["enable_chunked_prefill"]) == (1024, True)
    assert not HYBRID_ENV & set(dense["megatron_cfg"]["env_vars"])


def test_a_logprob_chunk_size_reaches_the_trainer_the_sampler_shares(monkeypatch):
    """Catches a chunk size the server takes at startup and the config then leaves out: Qwen3.5-9B's forward
    would score a whole 12288-token row's vocabulary at once."""
    policy = policy_config(monkeypatch, DENSE, {**ON, "megatron_logprob_chunk_size": 256})
    assert policy["logprob_chunk_size"] == 256 and policy["megatron_cfg"]["defer_fp32_logits"] is True
    with pytest.raises(ValueError, match="for a dense model only"):   # no run compared a model with experts
        policy_config(monkeypatch, MOE, {**ON, "megatron_logprob_chunk_size": 256})


@pytest.mark.parametrize("chunk", [IMAGE, IMAGE_POINTER, UNTYPED_POINTER])
@pytest.mark.parametrize("operation", ["forward", "forward_backward"])
def test_an_image_for_a_text_only_model_is_refused_before_any_pass(monkeypatch, operation, chunk):
    """Catches an image the converter drops without a word, sent as bytes or as a pointer, typed or not: the model would score
    or train the text beside it as the whole datum. A model built with its vision tower still takes the datum."""
    async def body(backend, handle, log):
        handle.text_only = True
        with pytest.raises(BackendError, match="datum 1 carries a chunk that is not text, and this model is served text-only"):
            await getattr(backend, operation)(handle, [ce_datum([1, 2, 3]), datum_with(chunk)], "cross_entropy")
        assert not [call for call in log if call.startswith("policy.")]
        handle.text_only = False
        await getattr(backend, operation)(handle, [datum_with(chunk)], "cross_entropy")
        assert [call for call in log if call.startswith("policy.")]

    run(make_rig(monkeypatch, megatron=True), body)
