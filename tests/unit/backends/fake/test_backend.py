"""FakeBackend: deterministic top-k sampling that validates against the result model, and a model's
training operations on its scheduler."""
import asyncio
import json

import pytest

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.common.scheduler import pass_key
from tinkercloud.training.backends.fake.backend import FAKE_MAX_TOPK, FakeBackend, logprobs_for, topk_for
from tinkercloud.training.models.requests import AdamParams, ModelInput
from tinkercloud.training.models.responses import validate_result
from tests.datums import ce_datum


PROMPT = [1, 2, 3, 4, 5]


def _fake_model():
    b = FakeBackend()
    return b, asyncio.run(b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw"))


def test_fake_topk_is_deterministic_and_validates():
    b, h = _fake_model()
    kw = dict(sampling_params={"max_tokens": 3, "seed": 1}, prompt_logprobs=True,
              topk_sample_logprobs=2, topk_prompt_logprobs=2)
    a = asyncio.run(b.sample(h, "r", PROMPT, 2, **kw))
    assert a == asyncio.run(b.sample(h, "r", PROMPT, 2, **kw))
    for seq in a["sequences"]:
        rows = seq["topk_sample_logprobs"]
        assert len(rows) == len(seq["tokens"])
        # rank 0 is the sampled token at its own logprob; ranks are best first
        assert [row[0] for row in rows] == list(zip(seq["tokens"], seq["logprobs"]))
        assert all(row[0][1] > row[1][1] for row in rows)
    assert a["topk_prompt_logprobs"][0] is None
    assert a["topk_prompt_logprobs"][1:] == topk_for(PROMPT, 2)[1:]
    assert [row[0][1] for row in a["topk_prompt_logprobs"][1:]] == logprobs_for(PROMPT)[1:]
    plain = asyncio.run(b.sample(h, "r", PROMPT, 1, sampling_params={"max_tokens": 3, "seed": 1}))
    assert "topk_sample_logprobs" not in plain["sequences"][0] and "topk_prompt_logprobs" not in plain
    out = validate_result("asample", a)
    assert out["sequences"][0]["topk_sample_logprobs"] == a["sequences"][0]["topk_sample_logprobs"]
    assert out["topk_prompt_logprobs"] == a["topk_prompt_logprobs"]


def test_fake_topk_has_distinct_token_ids():
    """Token 333 appeared at ranks 0 and 2 with different logprobs. Check every id across the wrap."""
    for token, row in enumerate(topk_for(list(range(1001)), FAKE_MAX_TOPK)):
        assert row[0][0] == token
        assert len({token_id for token_id, _ in row}) == FAKE_MAX_TOPK


@pytest.mark.parametrize("model_input,tokens", [
    ({"chunks": [{"tokens": [1, 2]}, {"type": "image", "tokens": [5]}, {"tokens": [3]}],
      "tokens": [4], "input_ids": [6]}, [1, 2, 3]),
    ({"chunks": [{"type": "image", "tokens": [5]}, {"tokens": [0]}]}, [0]),
    ({"chunks": [], "tokens": [2, 3], "input_ids": [4]}, [2, 3]),
    ({"input_ids": [3, 4]}, [3, 4]),
])
def test_forward_reads_the_same_input_form_as_validation(model_input, tokens):
    """Flat tokens must not override text chunks, and image tokens are not text tokens."""
    async def main():
        backend = FakeBackend()
        handle = await backend.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        try:
            datum = ce_datum(tokens).model_copy(update={"model_input": ModelInput.model_validate(model_input)})
            result = await backend.forward(handle, [datum], "cross_entropy")
            assert result["loss_fn_outputs"][0]["logprobs"]["data"] == logprobs_for(tokens)
        finally:
            await backend.close()
    asyncio.run(main())


def test_a_models_training_operations_run_one_at_a_time_in_arrival_order(tmp_path, monkeypatch):
    """Without the scheduler, the pass and the step behind a slow save run while it writes. A sampler
    save (persist=False) writes nothing and waits for nothing."""
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("FAKE_BACKEND_TRACE", str(trace))
    slow = tmp_path / "slow-c1"   # the fake writes a "slow-" save after save_delay_s
    slow.mkdir()

    async def main():
        b = FakeBackend({"save_delay_s": 0.2})
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        tasks = []
        for op in (b.save_checkpoint(h, slow, step=1),
                   b.forward_backward(h, [ce_datum([1, 2, 3])], "cross_entropy"),
                   b.save_checkpoint(h, tmp_path / "sampler", persist=False),
                   b.apply_optimizer_step(h, AdamParams(learning_rate=0.1))):
            tasks.append(asyncio.ensure_future(op))
            await asyncio.sleep(0)   # each reaches its submit before the next starts
        await asyncio.gather(*tasks)
    asyncio.run(main())
    ops = [(e["op"], e.get("persist")) for e in map(json.loads, trace.read_text().splitlines())]
    assert ops == [("create_model", None), ("save_checkpoint", False), ("save_checkpoint", True),
                   ("forward_backward", None), ("apply_optimizer_step", None)]


def test_a_saved_lora_keeps_alpha_zero(tmp_path):
    """Catches `alpha or rank` in the published adapter_config: a save of a LoRA created with alpha 0 wrote the rank."""
    async def main():
        b = FakeBackend()
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw",
                                 lora_config={"rank": 8, "alpha": 0})
        root = tmp_path / "ckpt"
        root.mkdir()
        await b.save_checkpoint(h, root, step=1)
        config = json.loads((root / "hf_adapter" / "adapter_config.json").read_text())
        assert config["lora_alpha"] == 0
        await b.close()
    asyncio.run(main())


def test_a_deleted_model_refuses_what_waited_behind_the_delete_and_what_comes_after(tmp_path, monkeypatch):
    """Without the scheduler, a pass sent while a delete runs ran beside it, on the model being deleted."""
    gate = tmp_path / "gate"
    gate.mkdir()
    monkeypatch.setenv("FAKE_BACKEND_GATE", str(gate))
    (gate / "m.delete.hold").touch()

    async def main():
        b = FakeBackend()
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        delete = asyncio.ensure_future(b.delete_model(h))
        await asyncio.sleep(0)
        behind = asyncio.ensure_future(b.forward(h, [ce_datum([1, 2])], "cross_entropy"))
        await asyncio.sleep(0.05)
        (gate / "m.delete.hold").unlink()
        await delete
        with pytest.raises(BackendError, match="is closed: model deleted"):
            await behind
        with pytest.raises(BackendError, match="is closed: model deleted"):
            await b.forward_backward(h, [ce_datum([1, 2])], "cross_entropy")
    asyncio.run(main())


def test_a_second_delete_of_a_model_is_refused():
    """Without the delete closing the scheduler, a second delete did nothing and reported success."""
    async def main():
        b = FakeBackend()
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        await b.delete_model(h)
        with pytest.raises(BackendError, match="is closed: model deleted"):
            await b.delete_model(h)
    asyncio.run(main())


def test_server_shutdown_refuses_what_waits_behind_a_running_save(tmp_path):
    """Without close() closing each model's scheduler, a pass queued at shutdown runs after it."""
    slow = tmp_path / "slow-c1"   # the fake writes a "slow-" save after save_delay_s
    slow.mkdir()

    async def main():
        b = FakeBackend({"save_delay_s": 0.2})
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        save = asyncio.ensure_future(b.save_checkpoint(h, slow, step=1))
        await asyncio.sleep(0)
        while h.scheduler.queued():   # the worker has taken the save
            await asyncio.sleep(0.005)
        behind = asyncio.ensure_future(b.forward_backward(h, [ce_datum([1, 2])], "cross_entropy"))
        while h.scheduler.queued() != 1:   # the pass waits behind the running save
            await asyncio.sleep(0.005)
        await b.close()
        await save
        with pytest.raises(BackendError, match="is closed: server shutdown"):
            await behind
    asyncio.run(main())


def test_a_pass_of_an_unknown_kind_is_refused():
    """Without the raising branch, a pass of any kind but forward ran as forward_backward."""
    from tinkercloud.training.backends.fake.backend import _PassInput   # here: main's fake has none

    async def main():
        b = FakeBackend()
        h = await b.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        with pytest.raises(BackendError, match="no pass of kind 'sample'"):
            await h.scheduler.submit_pass(pass_key("m", "sample", "cross_entropy", None),
                                          _PassInput([ce_datum([1, 2])], None))
    asyncio.run(main())


@pytest.mark.parametrize("with_datum", [False, True], ids=["only-empty", "after-real-pass"])
def test_an_empty_forward_backward_does_not_update_weights(with_datum):
    """An empty batch added a fake microbatch, so the next step moved by an extra learning rate."""
    async def main():
        backend = FakeBackend()
        handle = await backend.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
        try:
            if with_datum:
                await backend.forward_backward(handle, [ce_datum([1, 2])], "cross_entropy")
            result = await backend.forward_backward(handle, [], "cross_entropy")
            assert result["loss_fn_outputs"] == []
            assert result["metrics"]["loss:sum"] == 0.0

            step = await backend.apply_optimizer_step(handle, AdamParams(learning_rate=0.125))
            assert step["metrics"]["fake_w"] == (0.125 if with_datum else 0.0)
        finally:
            await backend.close()
    asyncio.run(main())
