"""AdamParams refuses a value that is not finite, as DimuonParams does. AdamW's constructor takes an
infinite learning rate, and its range checks never see the values a step writes into param_groups."""
import math

import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import AdamParams


def test_an_infinite_learning_rate_is_refused():
    """`learning_rate >= 0` passes inf: only the finite check refuses it."""
    with pytest.raises(ValidationError, match="learning_rate"):
        AdamParams(learning_rate=math.inf)
