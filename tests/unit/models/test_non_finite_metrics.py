"""A result with a number the server cannot stand behind is refused where it enters the server, for
every backend. A pass with an infinite loss was reported as done, and a step with a NaN gradient norm
as taken."""
import math

import pytest

from tinkercloud.training.models.responses import ResultShapeError, validate_result

NON_FINITE = [math.inf, -math.inf, math.nan]
PASS = {"loss_fn_output_type": "cross_entropy", "loss_fn_outputs": []}


@pytest.mark.parametrize("value", NON_FINITE)
@pytest.mark.parametrize("key", ["loss:sum", "clamped_positions:sum"])
@pytest.mark.parametrize("operation", ["forward", "forward_backward"])
def test_a_pass_result_with_a_non_finite_metric_is_refused_by_name(operation, key, value):
    """Every metric is read: a check of `loss:sum` alone passes the second key."""
    with pytest.raises(ResultShapeError, match=f"'{key}'.*not finite"):
        validate_result(operation, {**PASS, "metrics": {"n:sum": 1.0, key: value}})


@pytest.mark.parametrize("value", NON_FINITE)
@pytest.mark.parametrize("result", [
    lambda norm: {"grad_norm": norm},              # the field alone, as miles returns it
    lambda norm: {"metrics": {"grad_norm": norm}},
    lambda norm: {"metrics": {"grad_norm:mean": norm}},   # as megatron_bridge returns it
], ids=["field", "metric", "reduced metric"])
def test_a_step_result_with_a_non_finite_grad_norm_is_refused_by_name(result, value):
    """A check of the metrics alone passes a backend that returns the norm as the field, and a check of
    the bare key passes one that returns it with a reduction."""
    with pytest.raises(ResultShapeError, match="grad_norm.*not finite"):
        validate_result("optim_step", {"success": True, **result(value)})


@pytest.mark.parametrize("value", NON_FINITE)
def test_a_step_result_with_another_non_finite_metric_passes(value):
    """A backend that computes its loss inside the step has taken the step when the loss is known: a
    refusal over that metric reports a taken step as failed, and the client repeats it."""
    result = {"success": True, "grad_norm": 1.5, "metrics": {"grad_norm": 1.5, "loss": value}}
    passed = validate_result("optim_step", result)
    assert passed["grad_norm"] == 1.5 and passed["metrics"]["grad_norm"] == 1.5
    assert repr(passed["metrics"]["loss"]) == repr(value)   # by text: NaN is not equal to itself


def test_finite_results_pass_unchanged():
    """A refusal of large or negative numbers, or of a step that reports no norm, fails here."""
    metrics = {"loss:sum": -3.4e38, "n:sum": 0.0}
    assert validate_result("forward_backward", {**PASS, "metrics": metrics}) == {**PASS, "metrics": metrics}
    step = {"success": True, "grad_norm": 1e30, "metrics": {"grad_norm": 1e30}}
    assert validate_result("optim_step", step) == step
    assert validate_result("optim_step", {"success": True}) == {"success": True}
