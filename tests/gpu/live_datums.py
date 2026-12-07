"""Shared by the GPU suites that go through `live_sdk`: seeded RL and supervised datums whose loss
has a closed form."""
import torch

PROMPT, RESPONSE = 8, 8
N = PROMPT + RESPONSE
MASK = [0.0] * PROMPT + [1.0] * RESPONSE   # the advantage or weight per position: 1 on the response


def token_rows(count: int):
    g = torch.Generator().manual_seed(0)
    return [torch.randint(100, 5000, (N + 1,), generator=g).tolist() for _ in range(count)]


def sdk_rl_datum(types, tokens, sampler_logprobs):
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[N]),
            "logprobs": types.TensorData(data=sampler_logprobs, dtype="float32", shape=[N]),
            "advantages": types.TensorData(data=MASK, dtype="float32", shape=[N]),
        })


def sdk_ce_datum(types, tokens):
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[N]),
            "weights": types.TensorData(data=MASK, dtype="float32", shape=[N]),
        })

