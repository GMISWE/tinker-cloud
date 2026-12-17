"""SamplingParams.stop_token_ids: token ids typed as strictly as the ids `stop` carries."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import SamplingParams


@pytest.mark.parametrize("ids", [[True], ["7"], [7.0]])
def test_a_stop_token_id_that_is_not_an_int_is_a_validation_error(ids):
    """A lax `List[int]` took `True` as id 1, and `"7"` or `7.0` as id 7: the engine stopped on a token the client
    never sent as an id."""
    with pytest.raises(ValidationError) as exc:
        SamplingParams.model_validate({"max_tokens": 8, "stop_token_ids": ids})
    assert {e["loc"][0] for e in exc.value.errors()} == {"stop_token_ids"}


def test_a_negative_stop_token_id_is_a_validation_error():
    """stop_token_ids share the prompt's id type: a negative id is no token, so a stop on it never fires."""
    with pytest.raises(ValidationError) as exc:
        SamplingParams.model_validate({"max_tokens": 8, "stop_token_ids": [-1]})
    assert {(e["loc"][0], e["type"]) for e in exc.value.errors()} == {("stop_token_ids", "greater_than_equal")}
