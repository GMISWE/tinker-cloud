"""The MLX backend through the tinker SDK and this tree's own server: what a client's call does end to end,
which the unit suite's toy model and direct backend calls skip.

Needs Apple silicon with mlx and mlx-lm; the first run downloads the 4-bit model (about 300 MB).
"""
import pytest

pytest.importorskip("mlx", reason="needs Apple silicon with mlx")

import tinker
from tinker import types

from tests.conformance.conftest import API_KEY, Server

MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
CONTEXT = 32768   # the model's config.json, max_position_embeddings
END_OF_TURN = 151645   # <|im_end|>, the tokenizer's EOS


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    server = Server(tmp_path_factory.mktemp("live"), backend="mlx")
    try:
        server.wait_healthy(120)
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="module")
def training(server):
    service = tinker.ServiceClient(base_url=server.base_url, api_key=API_KEY)
    return service.create_lora_training_client(base_model=MODEL, rank=8)


@pytest.fixture(scope="module")
def tokenizer(training):
    return training.get_tokenizer()


def test_a_default_sample_ends_with_eos_and_prompt_logprobs_start_with_none(training, tokenizer):
    prompt = tokenizer.encode("<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n")
    sampler = training.save_weights_and_get_sampling_client(name="live")
    params = types.SamplingParams(max_tokens=64, temperature=0.0)
    result = sampler.sample(types.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params,
                            include_prompt_logprobs=True).result()
    sequence = result.sequences[0]
    print(f"\n[live] {len(sequence.tokens)} tokens, stop_reason {sequence.stop_reason}: "
          f"{tokenizer.decode(sequence.tokens)!r}")
    assert len(sequence.tokens) < 64 and sequence.tokens[-1] == END_OF_TURN
    assert sequence.stop_reason == "stop"
    assert len(result.prompt_logprobs) == len(prompt)
    assert result.prompt_logprobs[0] is None and all(value <= 0 for value in result.prompt_logprobs[1:])
    unstopped = sampler.sample(types.ModelInput.from_ints(prompt), num_samples=1,
                               sampling_params=types.SamplingParams(max_tokens=16, temperature=0.0, stop=[])).result()
    assert len(unstopped.sequences[0].tokens) == 16 and unstopped.sequences[0].stop_reason == "length"


def test_a_prompt_longer_than_2048_tokens_is_served(training, tokenizer):
    # the base refused it: every model had a context of 2048
    prompt = tokenizer.encode("word " * 2400)
    assert 2048 < len(prompt) < CONTEXT
    sampler = training.save_weights_and_get_sampling_client(name="long")
    params = types.SamplingParams(max_tokens=2, temperature=0.0, stop=[])
    result = sampler.sample(types.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params).result()
    assert len(result.sequences[0].tokens) == 2


def test_a_clipped_step_reports_the_norm_before_the_clip_and_a_clamped_ratio_is_counted(training, tokenizer):
    tokens = tokenizer.encode("The capital of France is Paris.")
    n = len(tokens) - 1
    inputs, targets = types.ModelInput.from_ints(tokens[:-1]), types.TensorData(data=tokens[1:], dtype="int64", shape=[n])

    def floats(values):
        return types.TensorData(data=values, dtype="float32", shape=[n])

    supervised = types.Datum(model_input=inputs, loss_fn_inputs={"target_tokens": targets, "weights": floats([1.0] * n)})
    training.forward_backward([supervised], "cross_entropy").result()
    step = training.optim_step(types.AdamParams(learning_rate=1e-5, grad_clip_norm=0.01)).result()
    print(f"\n[live] grad_norm {step.metrics['grad_norm']} under grad_clip_norm 0.01")
    assert step.metrics["grad_norm"] > 1.0

    # a sampling logprob of -1e30 at every position, advantage -1 on all but the first, 0 on the first
    extreme = types.Datum(model_input=inputs, loss_fn_inputs={
        "target_tokens": targets, "logprobs": floats([-1e30] * n), "advantages": floats([0.0] + [-1.0] * (n - 1))})
    result = training.forward_backward([extreme], "importance_sampling").result()
    print(f"[live] importance_sampling metrics {dict(result.metrics)}")
    assert result.metrics["clamped_positions:sum"] == n - 1
    # every active position is clamped, and a clamped position gets no gradient through the ratio
    step = training.optim_step(types.AdamParams(learning_rate=1e-5)).result()
    assert step.metrics["grad_norm"] == 0.0


def test_an_empty_pass_over_http_adds_no_gradient(server, training, tokenizer):
    """The SDK sends no empty pass, so this one is raw HTTP. Catches a route that refuses `data: []`, which the unit
    case's direct backend call passes, and an optim_step that is not refused after it."""
    def resolve(route, body):
        sent = server.post(f"/api/v1/{route}", {"model_id": training.model_id, **body})
        assert sent.status_code == 200, sent.text
        return server.post("/api/v1/retrieve_future", {"request_id": sent.json()["request_id"]}, timeout=60)

    tokens = tokenizer.encode("The capital of France is Paris.")
    n = len(tokens) - 1
    real = types.Datum(model_input=types.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs={
        "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[n]),
        "weights": types.TensorData(data=[1.0] * n, dtype="float32", shape=[n])})
    training.forward_backward([real], "cross_entropy").result()
    training.optim_step(types.AdamParams(learning_rate=1e-3)).result()

    empty = resolve("forward_backward", {"forward_backward_input": {"data": [], "loss_fn": "cross_entropy"}})
    assert empty.status_code == 200, empty.text
    assert empty.json()["loss_fn_outputs"] == [] and empty.json()["metrics"] == {"loss:sum": 0.0}
    step = resolve("optim_step", {"adam_params": {"learning_rate": 1e-3}})
    print(f"\n[live] optim_step after an empty pass: {step.status_code} {step.text}")
    assert step.status_code == 400 and step.json()["error"] == "[mlx] apply_optimizer_step: no gradients to step"
