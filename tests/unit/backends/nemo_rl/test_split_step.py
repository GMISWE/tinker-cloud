"""A nemo_rl optimizer step on NeMo RL's split train API: the first forward_backward opens it on the workers,
each forward_backward trains its own rows and returns their logprobs and loss, the optim_step closes it.
Stand-in policy and engine (step_stand_ins); the result conversion is the real one."""
import asyncio

import pytest
import torch

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl.loss_config import ROW_CLAMPED, ROW_LOSS
from tinkercloud.training.models.requests import AdamParams
from tests.datums import ce_datum, rl_datum

from .step_stand_ins import Batch, batch_of, make_rig, rows_of, run


def _ce(n, start=10):
    """`n` cross-entropy datums of lengths 3, 4, 5, ...; datum i's tokens start at start + 10 i."""
    return [ce_datum(list(range(start + 10 * i, start + 10 * i + 3 + i))) for i in range(n)]


def _rl(n):
    return [rl_datum([1, 2, 3], [2, 3, 4], [-0.5] * 3, [1.0] * 3) for _ in range(n)]


def _optim(backend, handle, lr=1e-4):
    return backend.apply_optimizer_step(handle, AdamParams(learning_rate=lr))


def _calls(log, *prefixes):
    return [c for c in log if c.startswith(prefixes)]


def test_a_step_opens_once_trains_each_call_and_closes_at_the_optim_step(monkeypatch):
    """Regression guarded: the old buffer kept behind the split API (nothing trained until optim_step); a step
    opened per forward_backward (the worker refuses a second open step); a cap passed unrounded (the worker
    refuses a gbs that is not a multiple of DP x MBS); the learning rate set after the update; a
    forward_backward that did not wait for an admitted sample before it slept the engine."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        release = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(handle):
                log.append("sample")
                await release.wait()
        in_flight = asyncio.create_task(sample())
        while "sample" not in log:
            await asyncio.sleep(0.005)
        first = asyncio.create_task(backend.forward_backward(handle, _ce(4), "cross_entropy"))
        await asyncio.sleep(0.05)
        assert not first.done() and "engine.sleep" not in log   # waits for the admitted sample
        release.set()
        await in_flight
        await first
        assert _calls(log, "engine.", "policy.prepare", "policy.begin", "policy.train") == [
            "engine.sleep", "policy.prepare_for_training", "policy.begin_train_step", "policy.train_microbatch"]
        await backend.forward_backward(handle, _ce(7), "cross_entropy")
        assert [(gbs, mbs) for _, gbs, mbs in handle.policy.begun] == [(1048572, 3)]
        # each call trained its own rows, padded to a multiple of DP x MBS = 6 with sample_mask 0
        assert [b.size for b in handle.policy.trained] == [6, 12]
        assert [b["sample_mask"].tolist() for b in handle.policy.trained] == [[1] * 4 + [0] * 2, [1] * 7 + [0] * 5]
        result = await _optim(backend, handle, lr=3e-5)
        assert _calls(log, "policy.set_learning_rate", "policy.finish", "refit") == [
            "policy.set_learning_rate(3e-05)", "policy.finish_train_step", "refit"]
        assert result["grad_norm"] == 1.0 and handle.weight_version == 1
        assert handle.generation_state == "generation_ready" and handle.step is None
        handle.policy.outcomes = [2.0]
        await backend.forward_backward(handle, _ce(1), "cross_entropy")
        assert log.count("policy.begin_train_step") == 2

    run(make_rig(monkeypatch, megatron=False, dp=2, mbs=3), body)


def test_on_the_split_layout_a_step_leaves_the_engine_and_its_samples(monkeypatch):
    """Regression guarded: a step on the split layout that drained the samples or slept the engine, which
    serves on its own GPUs through the step."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        release = asyncio.Event()

        async def sample():
            async with nb._sampling_slot(handle):
                log.append("sample")
                await release.wait()
                log.append("sample done")
        in_flight = asyncio.create_task(sample())
        while "sample" not in log:
            await asyncio.sleep(0.005)
        await backend.forward_backward(handle, _ce(2), "cross_entropy")
        await _optim(backend, handle)
        assert "sample done" not in log and handle.in_flight_samples == 1
        release.set()
        await in_flight
        assert not _calls(log, "engine.") and log.count("policy.finish_train_step") == 1

    run(make_rig(monkeypatch, megatron=False, colocated=False), body)


def test_a_forward_backward_returns_one_output_per_datum_and_its_loss(monkeypatch):
    """Regression guarded: outputs for the padding rows (DP x MBS = 6 rows for 4 datums), logprobs not cut
    to input length - 1, a loss summed over the padding rows too, and an optim_step that still reported
    the loss (two loss keys for one step) or logprobs."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.5]
        data = _ce(4)
        data[1].loss_fn_inputs["weights"].values = [1.0, 0.0, 1.0, 0.0]
        result = await backend.forward_backward(handle, data, "cross_entropy")
        outputs = [o["logprobs"]["data"] for o in result["loss_fn_outputs"]]
        # the stand-in's logprobs are each row's target tokens
        assert outputs == [[float(t) for t in range(10 * i + 11, 10 * i + 13 + i)] + [float(10 * i + 12 + i)]
                           for i in range(4)]
        assert [len(o) for o in outputs] == [3, 4, 5, 6]
        # the stand-in's row loss is the row's mask summed; a padding row repeats the last datum's mask
        assert result["metrics"] == {"loss:sum": 3 + 2 + 5 + 6}
        optim = await _optim(backend, handle)
        assert optim["grad_norm"] == 1.5 and optim["metrics"] == {} and optim["loss_fn_outputs"] == []

    run(make_rig(monkeypatch, megatron=False, dp=2, mbs=3), body)


@pytest.mark.parametrize("loss_fn, cfg, reported", [
    ("ppo", {"clip_low_threshold": 0.9, "clip_high_threshold": 1.1}, (0.9, 1.1)),
    ("ppo", None, (0.8, 1.2)),
    ("cispo", None, (0.0, 4.0)),
    ("cispo", {"clip_high_threshold": 2.0}, (0.0, 2.0)),
    ("importance_sampling", None, None),
    ("cross_entropy", None, None),
])
def test_a_forward_backward_reports_its_clip_range_and_clamp_count(monkeypatch, loss_fn, cfg, reported):
    """Regression guarded: a clipped loss whose call reported no range or the default for a call that sent
    its own; a range reported for a loss that clips nothing; a clamp count summed over the padding rows (the
    stand-in counts 1 for every row) or written for cross_entropy, which has no ratio to clamp."""
    async def body(backend, handle, log):
        data = _ce(3) if loss_fn == "cross_entropy" else _rl(3)
        metrics = (await backend.forward_backward(handle, data, loss_fn, cfg))["metrics"]
        clip = {k: v for k, v in metrics.items() if k.startswith("clip_")}
        assert clip == ({} if reported is None else {"clip_low_threshold:unique": reported[0],
                                                     "clip_high_threshold:unique": reported[1]})
        if loss_fn == "cross_entropy":
            assert "clamped_positions:sum" not in metrics
        else:
            assert metrics["clamped_positions:sum"] == 3

    run(make_rig(monkeypatch, megatron=False, dp=2, mbs=2), body)


def test_a_forward_backward_with_no_datums_trains_nothing_and_reports_a_zero_loss(monkeypatch):
    """Regression guarded: an empty call (every advantage of a GRPO batch 0) that opened a step and slept the
    engine, or reported no `loss:sum`; an optim_step with no step open that failed or trained."""
    async def body(backend, handle, log):
        result = await backend.forward_backward(handle, [], "importance_sampling")
        assert result["metrics"]["loss:sum"] == 0.0 and result["loss_fn_outputs"] == []
        assert handle.step is None and not _calls(log, "engine.", "policy.")
        optim = await _optim(backend, handle)
        assert optim["success"] is True and optim["grad_norm"] == 0.0 and optim["loss_fn_outputs"] == []
        assert not _calls(log, "engine.", "policy.") and handle.weight_version == 0

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_call_past_the_row_cap_is_refused_before_it_trains(monkeypatch):
    """Regression guarded: a cap checked after the dispatch, which leaves the refused rows' gradients in the
    step; a refusal that aborted the step and lost its earlier calls."""
    monkeypatch.setenv("NEMORL_STEP_ROW_CAP", "12")

    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, _ce(3), "cross_entropy")    # 6 rows padded
        await backend.forward_backward(handle, _ce(5), "cross_entropy")    # 6 rows padded: 12, the cap
        with pytest.raises(BackendError) as refused:
            await backend.forward_backward(handle, _ce(1), "cross_entropy")
        assert "cap of 12 rows" in str(refused.value) and "12 rows are in it" in str(refused.value)
        assert log.count("policy.train_microbatch") == 2 and "policy.abort_train_step" not in log
        assert (await _optim(backend, handle))["grad_norm"] == 1.0
        assert log.count("policy.finish_train_step") == 1

    run(make_rig(monkeypatch, megatron=False, dp=2, mbs=3), body)


@pytest.mark.parametrize("second, cfg", [("importance_sampling", None),
                                         ("ppo", {"clip_low_threshold": 0.7, "clip_high_threshold": 1.3})])
def test_another_loss_within_a_step_is_refused_before_it_trains(monkeypatch, second, cfg):
    """Regression guarded: a call of another loss or loss config trained under the loss the step opened with
    (begin_train_step fixes it on the workers), or its refusal aborted the step."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [1.0]
        await backend.forward_backward(handle, _rl(2), "ppo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2})
        with pytest.raises(BackendError) as refused:
            await backend.forward_backward(handle, _rl(2), second, cfg)
        assert "'ppo'" in str(refused.value) and repr(second) in str(refused.value)
        assert log.count("policy.train_microbatch") == 1 and "policy.abort_train_step" not in log
        assert (await _optim(backend, handle))["grad_norm"] == 1.0

    run(make_rig(monkeypatch, megatron=False), body)


def test_a_cap_below_one_dispatch_is_refused_naming_both(monkeypatch):
    """Regression guarded: a cap rounded down to 0 rows, which the worker's begin refuses with no word of the
    setting, or a step opened before the refusal."""
    monkeypatch.setenv("NEMORL_STEP_ROW_CAP", "5")

    async def body(backend, handle, log):
        with pytest.raises(BackendError) as refused:
            await backend.forward_backward(handle, _ce(1), "cross_entropy")
        assert "NEMORL_STEP_ROW_CAP=5" in str(refused.value) and "6 rows" in str(refused.value)
        assert handle.step is None and not _calls(log, "engine.", "policy.")

    run(make_rig(monkeypatch, megatron=False, dp=2, mbs=3), body)


class _ShardedWorkers:
    """The policy's worker group for `_train_microbatch`: each DP rank's train_microbatch returns the rows of
    the shard it got, as the stand-in loss shapes them."""

    def run_all_workers_sharded_data(self, method, data, **axes):
        assert method == "train_microbatch"
        return data

    def get_all_worker_results(self, shards):
        from nemo_rl.algorithms.loss.interfaces import CURR_LOGPROBS_KEY
        rows = [rows_of(Batch(dict(shard)), "importance_sampling") for shard in shards]
        return [{CURR_LOGPROBS_KEY: r.logprobs, ROW_LOSS: r.loss, ROW_CLAMPED: r.clamped} for r in rows]


@pytest.mark.parametrize("dynamic", [False, True])
def test_the_rows_come_back_in_the_order_of_the_batch(dynamic):
    """Regression guarded: rows joined in the order dynamic batching sorted them to (by length), which hands
    each datum another datum's logprobs and loss."""
    pytest.importorskip("nemo_rl", reason="the sharding is NeMo RL's BatchedDataDict")
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    lengths = [9, 4, 7, 5]   # dynamic batching sorts these
    data = [ce_datum(list(range(100 * i, 100 * i + n))) for i, n in enumerate(lengths)]
    batch = BatchedDataDict(batch_of(data).fields)

    class Policy:
        data_parallel_size = 2
        use_dynamic_batches = dynamic
        dynamic_batching_args = {"sequence_length_round": 1, "input_key": "input_ids",
                                 "input_lengths_key": "input_lengths"}
        cfg = {"dynamic_batching": {"train_mb_tokens": 64}}
        worker_group = _ShardedWorkers()

    rows = nb._train_microbatch(Policy(), batch)
    assert [int(r[0]) for r in rows.logprobs] == [100 * i + 1 for i in range(4)]
    assert rows.input_lengths == [n + 1 for n in lengths]
    assert torch.equal(torch.tensor(rows.loss), torch.tensor([float(n) for n in lengths]))
