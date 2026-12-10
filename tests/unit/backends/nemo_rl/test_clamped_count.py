"""The nemo_rl step result's `clamped_positions:sum`: the sum of the count the RL loss reports per
micro-batch of each rank."""
import importlib.util

import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed", allow_module_level=True)

from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter


def _step_metrics(all_mb_metrics: dict, loss_fn: str) -> dict:
    train_result = {"loss": 1.5, "grad_norm": 2.0, "all_mb_metrics": all_mb_metrics}
    return NemoRLDataConverter().backend_to_forward_backward_result(train_result, [], loss_fn=loss_fn)["metrics"]


def test_the_count_is_summed_over_micro_batches_and_ranks():
    """Regression guarded: `policy.train` hands back one count per micro-batch of each rank, in one flat
    list. A result that averages it, as the other per-micro-batch metrics are, reports 1.5 here; one
    that reads the first entry reports 3."""
    metrics = _step_metrics({"clamped_positions": [3, 0, 2, 1]}, "importance_sampling")
    assert metrics["clamped_positions:sum"] == 6
    assert isinstance(metrics["clamped_positions:sum"], int)


def test_a_cross_entropy_step_carries_no_count():
    """Regression guarded: a result that always writes the key reports 0 clamped positions for a loss
    that has no ratio to clamp."""
    assert "clamped_positions:sum" not in _step_metrics({"num_valid_samples": [4.0, 4.0]}, "cross_entropy")
