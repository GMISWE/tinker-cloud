"""A nemo_rl optimizer step of a clipped loss reports the clip range of its buffered calls, and the
step's loss is the one `policy.train()` returned. The policy and the converter are stand-ins."""
import pytest

from . import test_scheduler_order
from .test_scheduler_order import data, run, step

rig = test_scheduler_order.rig


def clip_keys(metrics):
    return {k: v for k, v in metrics.items() if k.startswith("clip_")}


@pytest.mark.parametrize("loss_fn, cfg, reported", [
    ("ppo", {"clip_low_threshold": 0.9, "clip_high_threshold": 1.1}, (0.9, 1.1)),
    ("ppo", None, (0.8, 1.2)),
    ("cispo", None, (0.0, 4.0)),
    ("cispo", {"clip_high_threshold": 2.0}, (0.0, 2.0)),
])
def test_a_clipped_step_reports_its_range_under_the_shared_keys(rig, loss_fn, cfg, reported):
    """The step reported `clip_low_threshold` and `clip_high_threshold` with no reduction, keys no other
    backend used; the buffered call's result reported nothing and still does."""
    async def body(backend, handle, policy):
        buffered = await backend.forward_backward(handle, data(2), loss_fn, cfg)
        assert buffered["metrics"] == {}
        result = await backend.apply_optimizer_step(handle, step())
        assert clip_keys(result["metrics"]) == {"clip_low_threshold:unique": reported[0],
                                                "clip_high_threshold:unique": reported[1]}
    run(rig, body)


@pytest.mark.parametrize("loss_fn", ["importance_sampling", "cross_entropy"])
def test_a_step_with_no_clip_reports_no_range(rig, loss_fn):
    """A step that reported the default range for any loss would report 0.8 and 1.2 for a loss that
    clipped nothing."""
    async def body(backend, handle, policy):
        await backend.forward_backward(handle, data(2), loss_fn)
        result = await backend.apply_optimizer_step(handle, step())
        assert clip_keys(result["metrics"]) == {}
    run(rig, body)


@pytest.mark.parametrize("megatron", [False, True])
def test_the_steps_loss_is_the_one_the_policy_returned(rig, megatron):
    """The step divided the policy's loss by the DP size times the CP size, so 4 training GPUs reported
    a quarter of the sum over the datums."""
    backend, handle, policy = rig
    handle.train_dp = 4
    handle.config["policy"]["megatron_cfg"] = {"enabled": megatron, "context_parallel_size": 2}
    handle.config["policy"]["dtensor_cfg"]["context_parallel_size"] = 2
    policy.train = lambda data, loss_fn, eval_mode, gbs: {"loss": 8.0, "grad_norm": 0.0, "curr_logprobs": []}
    handed = []
    backend._converter.backend_to_forward_backward_result = lambda train_result, data, loss_fn: (
        handed.append(train_result["loss"]) or {"metrics": {}, "grad_norm": 0.0})

    async def body(backend, handle, policy):
        await backend.forward_backward(handle, data(2), "cross_entropy")
        await backend.apply_optimizer_step(handle, step())
    run(rig, body)
    assert handed == [8.0]
