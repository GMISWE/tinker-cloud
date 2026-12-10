"""A datum whose model_input holds no tokens is refused with 400 when forward or forward_backward is posted,
as /asample refuses an empty prompt. Before this the pass was queued: the fake reported it as a pass of loss 0
and stepped on it, verl failed its future, and nemo_rl's and automodel's converters made it a 0-token tensor."""
import pytest
import tinker
from tinker import types


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=2)


def test_the_sdks_empty_datum_is_400_naming_it(model):
    """ModelInput.from_ints([]) is one text chunk holding no tokens, sent as proto: a check on the JSON
    arrival alone, or on the flat tokens form alone, passes it."""
    empty = types.Datum(model_input=types.ModelInput.from_ints([]), loss_fn_inputs={"weights": [], "target_tokens": []})
    with pytest.raises(tinker.BadRequestError) as refused:
        model.forward_backward([empty], "cross_entropy").result()
    assert refused.value.status_code == 400
    assert refused.value.body["error"] == "model_input of datum 0 holds no tokens", refused.value.body


@pytest.mark.parametrize("model_input", [
    {"tokens": []},   # the flat form, empty: a check of the chunks alone passes it
    {},               # no form at all: a check of the lists that are present passes it
])
def test_a_json_datum_with_no_tokens_is_400_naming_it(server, model, model_input):
    datum = {"model_input": model_input, "loss_fn_inputs": {
        "weights": {"data": [], "dtype": "float32", "shape": [0]},
        "target_tokens": {"data": [], "dtype": "int64", "shape": [0]}}}
    r = server.post("/api/v1/forward_backward", {"model_id": model.model_id, "forward_backward_input": {
        "data": [datum], "loss_fn": "cross_entropy"}})
    assert r.status_code == 400, (r.status_code, r.text)
    assert r.json()["error"] == "model_input of datum 0 holds no tokens"
