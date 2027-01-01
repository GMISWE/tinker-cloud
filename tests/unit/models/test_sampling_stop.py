"""SamplingParams.stop takes the forms the SDK's SamplingParams.stop declares: one string, strings, or token ids."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import SamplingParams


@pytest.mark.parametrize("fields, field", [
    ({"stop": 5}, "stop"),                              # stop[0] on an int: TypeError, a 500
    ({"stop": {"a": 1}}, "stop"),                       # stop[0] on a dict: KeyError, a 500
    ({"stop": [1], "stop_token_ids": "x"}, "stop_token_ids"),   # "x" + [1]: TypeError, a 500
    ({"stop": [1, "a"]}, "stop"),                       # a mixed list was moved whole, the error named stop_token_ids
    ({"stop": [True]}, "stop"),                         # a bool passed as token id 1
    ({"stop": ""}, "stop"),                             # queued: an empty string matches every text
    ({"stop": ["a", ""]}, "stop"),                      # a check of the single form, or of the first, passes it
])
def test_a_stop_of_no_sdk_form_is_a_validation_error_on_the_field_sent(fields, field):
    """Reading stop before Pydantic types it turns these into a 500, or blames a field the client did not send."""
    with pytest.raises(ValidationError) as exc:
        SamplingParams.model_validate({"max_tokens": 8, **fields})
    assert {e["loc"][0] for e in exc.value.errors()} == {field}


def test_stop_ids_join_the_stop_token_ids_already_sent():
    """A move that replaced stop_token_ids instead of extending it would drop the id 3 the client sent there."""
    params = SamplingParams.model_validate({"max_tokens": 8, "stop": [1, 2], "stop_token_ids": [3]})
    assert params.stop is None and set(params.stop_token_ids) == {1, 2, 3}


def test_a_single_stop_string_is_one_stop_sequence():
    params = SamplingParams.model_validate({"max_tokens": 8, "stop": "\n\n"})
    assert params.stop == ["\n\n"]
    assert params.stop_token_ids is None


def test_lists_keep_their_meaning():
    assert SamplingParams.model_validate({"max_tokens": 8, "stop": ["a", "b"]}).stop == ["a", "b"]
    ids = SamplingParams.model_validate({"max_tokens": 8, "stop": [5, 6]})
    assert ids.stop is None and ids.stop_token_ids == [5, 6]
