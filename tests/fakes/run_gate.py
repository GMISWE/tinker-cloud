"""`python run_gate.py <fault> <data dir> <gate.py> [gate args]`: one script of scripts/gates, unmodified, against the
fake-backend server at TINKER_BASE_URL, through the real SDK.

Doubles for what that server and a CPU machine lack: the HF model (the fake backend's logprobs), the tokenizer (the
fake backend's digits), an end of text for a chat reply, and the gates' /data (<data dir>). <fault> is what goes wrong:

  none                   nothing
  short-logprobs         each output of a forward_backward lacks its last logprob
  last-output-missing    a forward_backward returns one output too few
  last-output-twice      a forward_backward returns one output too many
  hf-one-token-off       the HF model scores each position's next token
  no-end-of-text         a chat reply runs to max_tokens
"""
import builtins
import os
import runpy
import sys
from types import SimpleNamespace

import tinker
import torch
import transformers
from tinker import types

FAULTS = ("none", "short-logprobs", "last-output-missing", "last-output-twice", "hf-one-token-off", "no-end-of-text")
VOCAB = 1000
CHAT_PROMPT = [11, 12, 13]

real_forward_backward = tinker.TrainingClient.forward_backward
real_sample = tinker.SamplingClient.sample
real_open = builtins.open


def altered(outputs, fault):
    if fault == "short-logprobs":
        return [{"logprobs": types.TensorData.from_torch(o["logprobs"].to_torch()[:-1])} for o in outputs]
    if fault == "last-output-missing":
        return outputs[:-1]
    if fault == "last-output-twice":
        return outputs + outputs[-1:]
    return outputs


def hf_model(fault):
    def forward(tokens):
        scored = tokens[0].roll(-1) if fault == "hf-one-token-off" else tokens[0]
        p = torch.exp(-(scored % 7) / 7.0)   # the fake backend's logprob at each position
        logits = torch.log((1 - p) / (VOCAB - 1)).unsqueeze(1).repeat(1, VOCAB)
        logits[torch.arange(len(p) - 1), tokens[0, 1:]] = torch.log(p[:-1])
        return SimpleNamespace(logits=logits.unsqueeze(0))

    forward.config = SimpleNamespace(vocab_size=VOCAB)
    return forward


def main():
    fault, data_dir, gate = sys.argv[1:4]
    if fault not in FAULTS:
        raise ValueError(f"fault {fault!r} is none of {FAULTS}")

    def forward_backward(self, *args, **kwargs):
        future = real_forward_backward(self, *args, **kwargs)   # not awaited here: a gate submits more before it waits

        def result():
            out = future.result()
            return SimpleNamespace(metrics=out.metrics, loss_fn_outputs=altered(out.loss_fn_outputs, fault))

        return SimpleNamespace(result=result)

    def sample(self, prompt, num_samples, sampling_params):
        # the fake backend puts a space between tokens, so this reply ends at its second one
        if fault != "no-end-of-text" and prompt.to_ints() == CHAT_PROMPT and sampling_params.stop is None:
            sampling_params = sampling_params.model_copy(update={"stop": [" "]})
        return real_sample(self, prompt, num_samples, sampling_params)

    def open_under_data_dir(path, *args, **kwargs):
        if str(path).startswith("/data/"):
            path = os.path.join(data_dir, os.path.basename(path))
        return real_open(path, *args, **kwargs)

    tinker.TrainingClient.forward_backward = forward_backward
    tinker.SamplingClient.sample = sample
    builtins.open = open_under_data_dir
    transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **k: hf_model(fault))
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(
        chat_template="chat", encode=lambda *a, **k: [5, 6, 7], decode=lambda tokens: " ".join(map(str, tokens)),
        apply_chat_template=lambda *a, **k: {"input_ids": CHAT_PROMPT}))
    sys.argv = sys.argv[3:]
    runpy.run_path(gate, run_name="__main__")


if __name__ == "__main__":
    main()
