"""Token ids in a prompt and in a datum's model_input: typed as strictly as the ids in `stop_token_ids`."""
import pytest
from pydantic import ValidationError

from tinkercloud.training.models.requests import ASampleRequest, Datum, SampleRequest

NOT_IDS = [[True], ["7"], [7.0]]


@pytest.mark.parametrize("ids", NOT_IDS)
@pytest.mark.parametrize("prompt", [lambda ids: {"tokens": ids}, lambda ids: {"input_ids": ids},
                                    lambda ids: {"chunks": [{"type": "encoded_text", "tokens": ids}]}])
def test_a_prompt_token_that_is_not_an_int_is_a_validation_error(prompt, ids):
    """A lax `List[int]` took `True` as token 1, and `"7"` or `7.0` as token 7: the model sampled from a prompt
    the client never sent as ids."""
    with pytest.raises(ValidationError) as exc:
        ASampleRequest.model_validate({"prompt": prompt(ids), "sampling_params": {"max_tokens": 1}})
    assert {e["loc"][0] for e in exc.value.errors()} == {"prompt"}


@pytest.mark.parametrize("ids", NOT_IDS)
@pytest.mark.parametrize("model_input", [lambda ids: {"tokens": ids}, lambda ids: {"input_ids": ids},
                                         lambda ids: {"chunks": [{"type": "encoded_text", "tokens": ids}]}])
def test_a_model_input_token_that_is_not_an_int_is_a_validation_error(model_input, ids):
    """The same lax read in a datum trained on token 1 or 7 where the client sent `true`, `"7"` or `7.0`."""
    with pytest.raises(ValidationError) as exc:
        Datum.model_validate({"model_input": model_input(ids), "loss_fn_inputs": {}})
    assert {e["loc"][0] for e in exc.value.errors()} == {"model_input"}


@pytest.mark.parametrize("ids", NOT_IDS)
def test_a_sync_sample_prompt_token_that_is_not_an_int_is_a_validation_error(ids):
    """`/api/v1/sample`'s `prompts` read the same way."""
    with pytest.raises(ValidationError) as exc:
        SampleRequest.model_validate({"prompts": [ids]})
    assert {e["loc"][0] for e in exc.value.errors()} == {"prompts"}


def test_int_token_ids_are_accepted():
    """The control: the forms the SDK sends still validate."""
    assert ASampleRequest.model_validate({"prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]}}
                                         ).prompt.get_tokens() == [1, 2]
    assert Datum.model_validate({"model_input": {"tokens": [3]}, "loss_fn_inputs": {}}).model_input.tokens == [3]


NEGATIVE_IDS = [[-1], [3, -100]]


@pytest.mark.parametrize("ids", NEGATIVE_IDS)
@pytest.mark.parametrize("prompt", [lambda ids: {"tokens": ids}, lambda ids: {"input_ids": ids},
                                    lambda ids: {"chunks": [{"type": "encoded_text", "tokens": ids}]}])
def test_a_negative_prompt_token_is_a_validation_error(prompt, ids):
    """No vocabulary has a negative id. Taken, it reached the engine: a torch embedding raises IndexError on it
    and MLX counts it from the end of the vocabulary (#363)."""
    with pytest.raises(ValidationError) as exc:
        ASampleRequest.model_validate({"prompt": prompt(ids), "sampling_params": {"max_tokens": 1}})
    assert {(e["loc"][0], e["type"]) for e in exc.value.errors()} == {("prompt", "greater_than_equal")}


@pytest.mark.parametrize("ids", NEGATIVE_IDS)
@pytest.mark.parametrize("model_input", [lambda ids: {"tokens": ids}, lambda ids: {"input_ids": ids},
                                         lambda ids: {"chunks": [{"type": "encoded_text", "tokens": ids}]}])
def test_a_negative_model_input_token_is_a_validation_error(model_input, ids):
    """The same id in a datum's model_input was queued for a training pass."""
    with pytest.raises(ValidationError) as exc:
        Datum.model_validate({"model_input": model_input(ids), "loss_fn_inputs": {}})
    assert {(e["loc"][0], e["type"]) for e in exc.value.errors()} == {("model_input", "greater_than_equal")}


@pytest.mark.parametrize("ids", NEGATIVE_IDS)
def test_a_negative_sync_sample_prompt_token_is_a_validation_error(ids):
    """`/api/v1/sample`'s `prompts` read the same way."""
    with pytest.raises(ValidationError) as exc:
        SampleRequest.model_validate({"prompts": [ids]})
    assert {(e["loc"][0], e["type"]) for e in exc.value.errors()} == {("prompts", "greater_than_equal")}


def test_token_id_zero_is_accepted():
    """The control for the lower bound: id 0 is a token (a bound of `gt=0` fails here)."""
    assert ASampleRequest.model_validate({"prompt": {"tokens": [0]}}).prompt.get_tokens() == [0]
    assert Datum.model_validate({"model_input": {"tokens": [0]}, "loss_fn_inputs": {}}).model_input.tokens == [0]
