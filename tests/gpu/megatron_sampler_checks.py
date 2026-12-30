"""What both suites of the megatron sampler check through the SDK. "Same bits": the logprob a token was sampled
with equals the one `forward` returns for it."""
import random
import statistics
import time

import requests

from tests.conformance.conftest import API_KEY

SERVER = dict(NUM_GPUS="2", NEMORL_MEGATRON="1", NEMORL_SAMPLER="megatron", NEMORL_MEGATRON_KV_CACHE_GB="1")
KV_CACHE_BYTES = 2 * 2**30   # of both engines, one per GPU


def random_tokens(seed: int, count: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 90000) for _ in range(count)]


def as_input(tokens):
    from tinker import types
    return types.ModelInput.from_ints(tokens)


def ce_datum(tokens):
    from tinker import types
    n = len(tokens) - 1
    return types.Datum(model_input=as_input(tokens[:-1]), loss_fn_inputs={
        "target_tokens": types.TensorData(data=tokens[1:], dtype="int64", shape=[n]),
        "weights": types.TensorData(data=[1.0] * n, dtype="float32", shape=[n])})


def trainer_logprobs(client, rows: list[list[int]]) -> list[list[float]]:
    """`forward`'s logprob of every token of each row but its first."""
    out = client.forward([ce_datum(row) for row in rows], "cross_entropy").result()
    return [o["logprobs"].data for o in out.loss_fn_outputs]


def ask(sampler, prompt, num_samples=1, **params):
    """A sample sent, not awaited; temperature 1 without top-p or top-k unless `params` says otherwise."""
    from tinker import types
    return sampler.sample(prompt=as_input(prompt), num_samples=num_samples,
                          sampling_params=types.SamplingParams(**{"max_tokens": 64, "temperature": 1.0, **params}))


def assert_same_bits(client, pairs, rows_per_forward: int = 32) -> None:
    """`pairs`: (prompt, sampled sequence). A NaN on either side is a difference."""
    differing = compared = 0
    for i in range(0, len(pairs), rows_per_forward):
        part = pairs[i:i + rows_per_forward]
        scored = trainer_logprobs(client, [prompt + seq.tokens for prompt, seq in part])
        for (_, seq), row in zip(part, scored, strict=True):
            assert seq.tokens and len(seq.logprobs) == len(seq.tokens)
            differing += sum(not a == b for a, b in zip(seq.logprobs, row[-len(seq.tokens):], strict=True))
            compared += len(seq.tokens)
    print(f"[same bits] {differing} of {compared} logprobs differ, {len(pairs)} sequences", flush=True)
    assert compared and differing == 0


def step(client, rows, learning_rate: float, between=None) -> float:
    """One optimizer step over two forward_backward calls; `between` runs after the first. Returns the gradient norm."""
    import tinker
    half = len(rows) // 2
    client.forward_backward([ce_datum(r) for r in rows[:half]], "cross_entropy").result()
    if between is not None:
        between()
    client.forward_backward([ce_datum(r) for r in rows[half:]], "cross_entropy").result()
    return client.optim_step(tinker.AdamParams(learning_rate=learning_rate)).result().metrics["grad_norm"]


def check_same_bits_after_each_sync(client):
    """Catches a sync that leaves old weights or old CUDA graphs in the engine, and a kernel whose result
    depends on the batch: the requests run together in the engine and in another batch in the trainer."""
    train = [random_tokens(100 + i, 48) for i in range(4)]
    prompts = [random_tokens(i, 5 + 7 * i) for i in range(12)]
    seen = []
    for round_ in range(4):
        if round_ == 3:
            client.save_state("between-syncs").result()
        sampler = client.save_weights_and_get_sampling_client().result()
        sent = [ask(sampler, p, num_samples=3, seed=i) for i, p in enumerate(prompts)]
        assert_same_bits(client, [(p, seq) for p, f in zip(prompts, sent) for seq in f.result().sequences])
        scored = [sampler.compute_logprobs(as_input(p)) for p in prompts]
        rows = trainer_logprobs(client, prompts)
        for future, row in zip(scored, rows, strict=True):
            logprobs = future.result()
            assert logprobs[0] is None and list(logprobs[1:]) == list(row)
        assert rows[-1] not in seen, "the step before this sync did not move the weights"
        seen.append(rows[-1])
        step(client, train, learning_rate=1e-3)
    return client.save_weights_and_get_sampling_client().result()


def check_a_sample_inside_a_step(client):
    """Catches a sample that drops or changes the gradients of the open step. At learning rate 0 the weights stay,
    so the same data give the same gradient norm, up to the spread the step has without a sample (about 2e-4
    of the norm on Qwen2.5-0.5B and on a small Qwen3-MoE). The sampled step stays inside that spread. A sample
    inside a step is served only by an engine that holds the current weights, so a sampler save comes before it."""
    rows = [random_tokens(200 + i, 64) for i in range(4)]
    prompt = random_tokens(1, 20)
    alone = [step(client, rows, 0.0) for _ in range(6)]
    spread = max(alone) - min(alone)
    assert spread < 1e-3 * min(alone), f"the step does not repeat without a sample: {alone}"
    one_row_less = step(client, rows[:3], 0.0)
    assert abs(one_row_less - alone[0]) > 10 * spread, "the norm does not see which data the step held"

    def sample():
        assert len(ask(sampler, prompt, seed=1, stop=[]).result().sequences[0].tokens) == 64

    sampled = []
    for _ in range(3):
        sampler = client.save_weights_and_get_sampling_client().result()
        sampled.append(step(client, rows, 0.0, between=sample))
    print(f"[same step] gradient norm alone {alone}, with a sample inside {sampled}, a row less {one_row_less}", flush=True)
    assert all(min(alone) - spread <= norm <= max(alone) + spread for norm in sampled)
    sampler = client.save_weights_and_get_sampling_client().result()
    step(client, rows, 1e-3, between=sample)
    sampler = client.save_weights_and_get_sampling_client().result()
    assert_same_bits(client, [(prompt, seq) for seq in ask(sampler, prompt, num_samples=4, seed=2).result().sequences])
    return sampler


def check_a_long_prompt(client, sampler, prompt_tokens: int):
    """Catches a prompt of several prefill steps scored on the wrong positions, or continued from a state the
    steps before it did not leave."""
    prompt = random_tokens(3, prompt_tokens)
    assert_same_bits(client, [(prompt, ask(sampler, prompt, seed=1, stop=[]).result().sequences[0])])
    assert list(sampler.compute_logprobs(as_input(prompt)).result()[1:]) == list(trainer_logprobs(client, [prompt])[0])


def check_long_prompts_and_a_full_kv_cache(client, sampler, *, prompt_tokens: int, num_requests: int, new_tokens: int,
                                           kv_bytes_per_token: int):
    """`check_a_long_prompt`, then catches a full KV cache that hangs, drops a request, or resumes one with
    other bits."""
    import tinker
    check_a_long_prompt(client, sampler, prompt_tokens)

    prompts = [random_tokens(1000 + i, 50) for i in range(num_requests)]
    needed = num_requests * (50 + new_tokens) * kv_bytes_per_token
    assert needed > 1.3 * KV_CACHE_BYTES, f"the requests need {needed / 2**30:.1f} GiB of KV cache, so they fit"
    began = time.time()
    sent = [ask(sampler, p, seed=i, max_tokens=new_tokens, stop=[]) for i, p in enumerate(prompts)]
    behind = client.forward_backward([ce_datum(p) for p in prompts[:2]], "cross_entropy")
    sequences = [f.result(timeout=600).sequences[0] for f in sent]
    print(f"[kv cache] {num_requests} x {new_tokens} tokens in {time.time() - began:.0f}s", flush=True)
    assert [len(s.tokens) for s in sequences] == [new_tokens] * num_requests
    behind.result(timeout=300)
    client.optim_step(tinker.AdamParams(learning_rate=0.0)).result()
    assert_same_bits(client, list(zip(prompts, sequences)), rows_per_forward=8)


def check_a_cancelled_sample_frees_the_gpus(client, sampler, base_url: str):
    """Catches a cancel that ends the future only: the pass behind it would wait for all the tokens."""
    prompt, rows = random_tokens(4, 12), [random_tokens(5, 12)]

    def pass_seconds(cancelled_seq_id=None) -> float:
        ask(sampler, prompt, max_tokens=8).result()   # the engine holds the GPUs before each measurement
        if cancelled_seq_id is not None:
            headers = {"X-API-Key": API_KEY}
            answer = requests.post(f"{base_url}/api/v1/asample", headers=headers, timeout=30, json={
                "sampling_session_id": sampler._sampling_session_id, "seq_id": cancelled_seq_id, "num_samples": 4,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": prompt}]},
                "sampling_params": {"max_tokens": 16000, "temperature": 1.0, "stop": []}})
            assert answer.status_code == 200, answer.text
            time.sleep(1.0)   # it is generating by now
            assert requests.post(f"{base_url}/api/v1/cancel_future", headers=headers, timeout=30,
                                 json={"request_id": answer.json()["request_id"]}).status_code == 204
        began = time.time()
        trainer_logprobs(client, rows)
        return time.time() - began

    pass_seconds()   # not counted: the first one warms up
    idle = [pass_seconds() for _ in range(3)]
    cancelled = [pass_seconds(900001 + i) for i in range(3)]
    print(f"[cancel] a pass behind an idle engine {idle}, behind a cancelled sample {cancelled}", flush=True)
    assert statistics.median(cancelled) < 1.5 * statistics.median(idle)
