"""The log line of each GPU handover, over a stand-in policy; the reading itself needs GPUs
(`tests/gpu/test_nemo_rl_gpu_handover.py`)."""
import json
import logging
import threading
import time

import pytest

from tinkercloud.training.backends.common import gpu_memory
from tinkercloud.training.backends.nemo_rl import backend as nb
from tests.datums import ce_datum
from tests.unit.backends.nemo_rl.step_stand_ins import make_rig, run, step


def handovers(caplog):
    return [json.loads(r.getMessage().removeprefix("GPU handover ")) for r in caplog.records
            if r.getMessage().startswith("GPU handover ")]


@pytest.mark.parametrize("colocated", [True, False])
def test_each_handover_logs_what_every_rank_holds(monkeypatch, caplog, colocated):
    """Catches a handover that logs nothing, and one logged on the split layout, where nothing changes hands."""
    ranks = [{"allocated": 1.0}, {"allocated": 2.0}]
    rig = make_rig(monkeypatch, megatron=True, colocated=colocated)
    monkeypatch.setattr(nb, "_held_by_rank", lambda policy: ranks)
    rig[1].policy.outcomes = [0.5]

    async def body(backend, handle, log):
        with caplog.at_level(logging.INFO):
            await step(backend, handle)

    run(rig, body)
    lines = handovers(caplog)
    assert [(line["to"], line["operation"]) for line in lines] == (
        [("trainer", "forward_backward"), ("engine", "apply_optimizer_step")] if colocated else [])
    assert all(line["ranks_gib"] == ranks and line["model_id"] == "m" for line in lines)
    assert [line["weight_version"] for line in lines] == ([0, 1] if colocated else [])


def test_an_operation_that_finds_the_gpus_with_the_trainer_logs_nothing(monkeypatch, caplog):
    """Catches a line per pass: a step of several passes would then read as several handovers."""
    rig = make_rig(monkeypatch, megatron=True)

    async def body(backend, handle, log):
        with caplog.at_level(logging.INFO):
            for _ in range(3):
                await backend.forward_backward(handle, [ce_datum([1, 2, 3])], "cross_entropy")

    run(rig, body)
    assert [line["to"] for line in handovers(caplog)] == ["trainer"]


def test_a_reading_that_fails_leaves_the_model_training(monkeypatch, caplog):
    """Catches a log line that costs the model: a driver error, or a reading that does not end, failed the handover."""
    from ray.exceptions import GetTimeoutError
    rig = make_rig(monkeypatch, megatron=True)

    def unreadable(policy):
        raise GetTimeoutError("no answer")

    monkeypatch.setattr(nb, "_held_by_rank", unreadable)
    rig[1].policy.outcomes = [0.5, 0.5]

    async def body(backend, handle, log):
        await step(backend, handle)
        await step(backend, handle)
        assert handle.failure is None and handle.weight_version == 2

    run(rig, body)
    assert "could not be read: GetTimeoutError" in caplog.text and handovers(caplog) == []


def test_no_sample_is_admitted_before_the_new_weight_version_is_the_latest(monkeypatch):
    """Catches a sample let in while the handover to the engine is read: the engine holds the new weights and the
    handle still names the old version as the latest."""
    rig = make_rig(monkeypatch, megatron=True)
    handle = rig[1]
    admitted = []

    def read(policy):
        admitted.append(handle.admits_samples)
        return []

    monkeypatch.setattr(nb, "_held_by_rank", read)
    handle.policy.outcomes = [0.5]

    async def body(backend, handle, log):
        await step(backend, handle)
        assert handle.admits_samples and handle.weight_version == handle.generation_synced_version == 1

    run(rig, body)
    assert admitted == [False, False]


def test_a_driver_that_hangs_does_not_hold_the_worker(monkeypatch):
    """Catches a reading that keeps the one call slot of a DTensor worker: the next pass would wait behind it."""
    answer = threading.Event()
    monkeypatch.setattr(gpu_memory, "held_now", lambda device: answer.wait(30) and {})
    began = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            gpu_memory.held_now_within(0.1, 1)
        assert time.monotonic() - began < 10
    finally:
        answer.set()
