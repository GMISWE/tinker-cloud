"""A forward or forward_backward metric key is one name, one colon, one reduction: the SDK unpacks
`key.split(":")` into exactly two parts."""
import re

import pytest

from tinkercloud.training.models.responses import METRIC_REDUCTIONS, ResultShapeError, validate_result

FB = {"loss_fn_output_type": "cross_entropy", "loss_fn_outputs": []}


@pytest.mark.parametrize("key", ["a:b:sum", "gpu:0:max", "a::sum"])
@pytest.mark.parametrize("op", ["forward_backward", "forward"])
def test_a_key_that_is_not_one_name_and_one_reduction_is_refused_by_name(op, key):
    """`a:b:sum` passed, because only the text after the last colon was read; the SDK then failed on it
    with an unpacking error that names no key."""
    with pytest.raises(ResultShapeError, match=re.escape(f"metric keys ['{key}']")):
        validate_result(op, {**FB, "metrics": {"loss:sum": 1.0, key: 0.0}})


@pytest.mark.parametrize("reduction", sorted(METRIC_REDUCTIONS))
def test_one_name_with_each_reduction_passes(reduction):
    """A check that refused a colon anywhere, or a reduction of the SDK's set, would refuse a key the
    SDK reduces."""
    metrics = {f"loss:{reduction}": 1.0}
    assert validate_result("forward_backward", {**FB, "metrics": metrics})["metrics"] == metrics
