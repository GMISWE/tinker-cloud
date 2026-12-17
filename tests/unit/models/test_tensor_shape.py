"""refuse_misshapen_inputs: a loss input's stated shape holds exactly the values it carries. Before this the
shape was taken as sent: verl refused a mismatch in the task, nemo_rl, automodel and torchtitan flattened the
values and trained on them, and check_target_rank read a target's rank from a shape its values did not have."""
import re

import numpy as np
import pytest

from tinkercloud.training.models.requests import Datum, refuse_misshapen_inputs


def _datum(values, shape, name="weights"):
    return Datum.model_validate({"model_input": {"tokens": [3, 4, 5]}, "loss_fn_inputs": {
        "target_tokens": {"data": [4, 5, 6], "dtype": "int64", "shape": [3]},
        name: {"data": values, "dtype": "float32", "shape": shape}}})


@pytest.mark.parametrize("shape", [[7], [2], [3, 2], [0]])
def test_a_shape_that_does_not_hold_the_values_is_refused(shape):
    """Three values under a shape of another size: a check of the rank alone passes [7]."""
    message = f"loss_fn_inputs['weights'] of datum 0: shape {shape} holds "
    with pytest.raises(ValueError, match=re.escape(message) + r"\d+ values; data carries 3$"):
        refuse_misshapen_inputs([_datum([1.0, 2.0, 3.0], shape)])


@pytest.mark.parametrize("shape", [[-3], [-1, -3]])
def test_a_negative_dimension_is_refused(shape):
    """[-1, -3] holds 3 values by its product: a check of the product alone passes it."""
    message = f"loss_fn_inputs['weights'] of datum 0: shape {shape} has a negative dimension"
    with pytest.raises(ValueError, match=re.escape(message)):
        refuse_misshapen_inputs([_datum([1.0, 2.0, 3.0], shape)])


def test_an_array_arrival_is_checked_as_a_list_is():
    """A proto body's values arrive as a 1-D array: a check that counts list items alone passes it."""
    datum = _datum(np.asarray([1.0, 2.0, 3.0], dtype=np.float32), [4])
    with pytest.raises(ValueError, match=re.escape("shape [4] holds 4 values; data carries 3")):
        refuse_misshapen_inputs([datum])


def test_the_refusal_names_the_datum_and_the_input():
    """A later datum and another input: a check of the first datum or of `weights` alone passes it."""
    good = _datum([1.0, 1.0, 1.0], [3])
    bad = _datum([0.5, 0.5, 0.5], [7], name="advantages")
    with pytest.raises(ValueError, match=re.escape("loss_fn_inputs['advantages'] of datum 1: shape [7]")):
        refuse_misshapen_inputs([good, bad])


@pytest.mark.parametrize("values, shape", [
    ([1.0, 2.0, 3.0], [3]),
    ([1, 2, 3, 4, 5, 6], [3, 2]),     # an [N, K] input, flattened as the SDK sends it
    ([1.0], []),                     # a scalar: the product of no dimensions is 1
    ([], [0]),
    ([], [0, 4]),
    ([1.0, 2.0], None),              # no shape on the wire: a flat list
])
def test_a_shape_that_holds_the_values_is_accepted(values, shape):
    """The control: the shapes the SDK sends, and a tensor sent with none."""
    refuse_misshapen_inputs([_datum(values, shape)])
