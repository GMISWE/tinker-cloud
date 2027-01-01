"""A model whose backend failed it, as the real SDK and raw HTTP see it. The fake backend fails a model
at an optimizer step while `<gate>/<model_id>.step.fail_model` exists.

A request the model had accepted (the one that failed it, one queued behind it, a sample in flight)
resolves as Tinker's RequestFailedResponse: `retrieve_future` answers 200 `{"error", "category"}` and the
SDK raises RequestFailedError without submitting the request again. A request submitted afterwards is
refused with 410. The model can only be unloaded."""
import time

import httpx
import pytest
import tinker
from tinker.types.request_error_category import RequestErrorCategory

from .conftest import make_datum

ADAM = {"learning_rate": 1e-3}
TOKENS = [3, 4, 5, 6]


def _fb_body(model_id):
    datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS[:-1]}]},
             "loss_fn_inputs": {"weights": {"data": [1.0] * 3, "dtype": "float32", "shape": [3]},
                                "target_tokens": {"data": TOKENS[1:], "dtype": "int64", "shape": [3]}}}
    return {"model_id": model_id, "forward_backward_input": {"data": [datum], "loss_fn": "cross_entropy"}}


def _future(server, submit):
    """The `retrieve_future` response of an accepted submit."""
    assert submit.status_code == 200, submit.text
    return server.post("/api/v1/retrieve_future", {"request_id": submit.json()["request_id"]}, timeout=60)


def _step(client):
    client.forward_backward([make_datum(TOKENS)], "cross_entropy").result()
    return client.optim_step(tinker.AdamParams(**ADAM)).result()


def _names_the_failure(text, model_id, server):
    """The model, that it can only be deleted, and the backend's own reason."""
    return model_id in text and "failed and can only be deleted" in text and f"step failed by {server.gate}" in text


@pytest.fixture
def sent(monkeypatch):
    """The path of every request the SDK sends, in order, heartbeats and telemetry left out."""
    paths = []
    send = httpx.AsyncClient.send

    async def recorded(self, request, **kw):
        if "heartbeat" not in request.url.path and "telemetry" not in request.url.path:
            paths.append(request.url.path)
        return await send(self, request, **kw)

    monkeypatch.setattr(httpx.AsyncClient, "send", recorded)
    return paths


@pytest.fixture
def model(service_client, server):
    """A model that has trained one step, saved a checkpoint and holds a sampler; unloaded at the end,
    failed or not. Yields (training client, sampler, the checkpoint's path, the gate file that fails it)."""
    client = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()
    _step(client)
    checkpoint = client.save_state("before").result().path
    sampler = client.save_weights_and_get_sampling_client().result()
    fail = server.gate / f"{client.model_id}.step.fail_model"
    try:
        yield client, sampler, checkpoint, fail
    finally:
        fail.unlink(missing_ok=True)
        server.post("/api/v1/unload_model", {"model_id": client.model_id})


def test_the_step_that_fails_the_model_raises_request_failed_in_the_sdk(model, server, sent):
    """Regression guarded: the step failed as an ordinary request (400), which names no failed model
    and which the SDK raises as a plain error of the request."""
    client, _, _, fail = model
    fail.touch()
    client.forward_backward([make_datum(TOKENS)], "cross_entropy").result()
    with pytest.raises(tinker.RequestFailedError) as failed:
        client.optim_step(tinker.AdamParams(**ADAM)).result(timeout=60)
    assert failed.value.category == RequestErrorCategory.Server
    assert _names_the_failure(failed.value.message, client.model_id, server), failed.value.message
    assert sent.count("/api/v1/optim_step") == 1


def test_the_training_run_of_a_failed_model_reads_corrupted(model, server, rest):
    """Regression guarded: nothing wrote `corrupted` after the create, so `tinker run list` showed a model
    that can only be deleted as OK. Unloading the model keeps the mark."""
    client, _, _, fail = model
    assert not rest.get_training_run(client.model_id).result().corrupted
    fail.touch()
    with pytest.raises(tinker.RequestFailedError):
        _step(client)
    assert rest.get_training_run(client.model_id).result().corrupted

    assert _future(server, server.post("/api/v1/unload_model", {"model_id": client.model_id})).status_code == 200
    assert rest.get_training_run(client.model_id).result().corrupted


def test_requests_queued_behind_the_failing_step_answer_200_with_the_failure(model, server):
    """Regression guarded: a request queued behind the failing one reached the backend (its closed
    scheduler: a 400 that names no failure), or answered 410 at `retrieve_future`, which makes the SDK
    submit the request again. The pass held ahead of the step ran before the failure and keeps its result."""
    client, _, _, fail = model
    model_id = client.model_id
    hold = server.gate / f"{model_id}.fb.hold"
    hold.touch()
    fail.touch()
    step = {"model_id": model_id, "adam_params": ADAM}
    try:
        held = server.post("/api/v1/forward_backward", _fb_body(model_id))
        behind = [server.post(path, body) for path, body in (
            ("/api/v1/optim_step", step), ("/api/v1/optim_step", step),
            ("/api/v1/forward_backward", _fb_body(model_id)),
            ("/api/v1/save_weights", {"model_id": model_id, "path": "queued"}))]
    finally:
        hold.unlink()
    completed = _future(server, held)
    assert completed.status_code == 200 and "loss_fn_outputs" in completed.json(), completed.text
    for submit in behind:
        answer = _future(server, submit)
        assert answer.status_code == 200, answer.text
        assert set(answer.json()) == {"error", "category"} and answer.json()["category"] == "server", answer.text
        assert _names_the_failure(answer.json()["error"], model_id, server), answer.text


def test_a_sample_in_flight_when_the_model_fails_answers_with_the_failure(model, server, sent):
    """Regression guarded: the sample answered 400 with its own error (the engine it ran on was gone),
    which names no failed model. One sample goes through the SDK, one through raw HTTP by the
    checkpoint's path."""
    client, sampler, checkpoint, fail = model
    model_id = client.model_id
    hold = server.gate / f"{model_id}.sample.hold"
    hold.touch()
    try:
        prompt = tinker.ModelInput.from_ints(TOKENS)
        in_flight = sampler.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(max_tokens=2))
        deadline = time.monotonic() + 30
        while "/api/v1/asample" not in sent:
            assert time.monotonic() < deadline, "the SDK never submitted the sample"
            time.sleep(0.01)
        raw = server.post("/api/v1/asample", {"model_path": checkpoint, "prompt": {"chunks": [
            {"type": "encoded_text", "tokens": TOKENS}]}, "sampling_params": {"max_tokens": 2}})
        assert raw.status_code == 200, raw.text
        fail.touch()
        with pytest.raises(tinker.RequestFailedError):
            _step(client)
    finally:
        hold.unlink()
    answer = _future(server, raw)
    assert answer.status_code == 200, answer.text
    assert set(answer.json()) == {"error", "category"} and answer.json()["category"] == "server", answer.text
    assert _names_the_failure(answer.json()["error"], model_id, server), answer.text
    with pytest.raises(tinker.RequestFailedError) as failed:
        in_flight.result(timeout=60)
    assert failed.value.category == RequestErrorCategory.Server
    assert _names_the_failure(failed.value.message, model_id, server), failed.value.message
    assert sent.count("/api/v1/asample") == 1


def test_a_submit_on_a_failed_model_is_refused_with_410_and_sent_once(model, server, sent):
    """Regressions guarded: a submit accepted on a failed model (its future then fails, and a client
    that pipelines keeps feeding a dead model); 404, which says the model is gone when it still holds
    its place; and a status the SDK retries, which would send each request again and again."""
    client, sampler, checkpoint, fail = model
    model_id = client.model_id
    fail.touch()
    with pytest.raises(tinker.RequestFailedError):
        _step(client)

    prompt = {"chunks": [{"type": "encoded_text", "tokens": TOKENS}]}
    forward = _fb_body(model_id)
    forward["forward_input"] = forward.pop("forward_backward_input")
    raw = {
        "/api/v1/optim_step": {"model_id": model_id, "adam_params": ADAM},
        "/api/v1/forward_backward": _fb_body(model_id),
        "/api/v1/forward": forward,
        "/api/v1/save_weights": {"model_id": model_id, "path": "after"},
        "/api/v1/save_weights_for_sampler": {"model_id": model_id, "path": "after"},
        "/api/v1/load_weights": {"model_id": model_id, "path": checkpoint},
        "/api/v1/asample": {"model_path": checkpoint, "prompt": prompt, "sampling_params": {"max_tokens": 2}},
    }
    for path, body in raw.items():
        refused = server.post(path, body)
        assert refused.status_code == 410, (path, refused.status_code, refused.text)
        assert _names_the_failure(refused.text, model_id, server), (path, refused.text)

    datum = make_datum(TOKENS)
    through_the_sdk = [   # (the path the SDK posts the call to, the call)
        ("/api/v1/optim_step", lambda: client.optim_step(tinker.AdamParams(**ADAM)).result(timeout=60)),
        ("/api/v1/forward_backward", lambda: client.forward_backward([datum], "cross_entropy").result(timeout=60)),
        # the SDK sends a forward to the forward_backward route, marked forward-only
        ("/api/v1/forward_backward", lambda: client.forward([datum], "cross_entropy").result(timeout=60)),
        ("/api/v1/save_weights", lambda: client.save_state("after").result(timeout=60)),
        ("/api/v1/save_weights_for_sampler", lambda: client.save_weights_for_sampler("after").result(timeout=60)),
        # load_weights goes raw only: tinker 0.43.0's TrainingClient has no load_state
        ("/api/v1/asample", lambda: sampler.sample(
            prompt=tinker.ModelInput.from_ints(TOKENS), num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=2)).result(timeout=60)),
    ]
    for path, submit in through_the_sdk:
        del sent[:]
        with pytest.raises(tinker.APIStatusError) as refused:
            submit()
        assert refused.value.status_code == 410, (path, refused.value)
        assert _names_the_failure(str(refused.value), model_id, server), (path, str(refused.value))
        assert sent == [path], (path, sent)   # one request, and no poll of a future


def test_a_failed_model_unloads_and_another_model_trains_on(model, server, service_client):
    """Regressions guarded: an unload refused like every other request of the failed model, which then
    holds its place for good; and a failure that reaches a model beside it."""
    client, _, _, fail = model
    other = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()
    try:
        before = _step(other).metrics["fake_w"]
        fail.touch()
        with pytest.raises(tinker.RequestFailedError):
            _step(client)
        assert _step(other).metrics["fake_w"] > before

        unload = server.post("/api/v1/unload_model", {"model_id": client.model_id})
        assert unload.status_code == 200, unload.text
        assert _future(server, unload).status_code == 200
        gone = server.post("/api/v1/optim_step", {"model_id": client.model_id, "adam_params": ADAM})
        assert gone.status_code == 404, gone.text
        assert _step(other).metrics["fake_w"] > before
    finally:
        server.post("/api/v1/unload_model", {"model_id": other.model_id})
