"""ForwardBackwardRequest's flat {data, loss_fn} form, nested into forward_backward_input."""
from tinkercloud.training.models.requests import ForwardBackwardRequest

DATUM = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]},
         "loss_fn_inputs": {}}


def test_the_flat_form_leaves_the_callers_dict_as_sent():
    """The before-validator popped `data` and `loss_fn` from the dict the caller passed and wrote a key into it."""
    body = {"model_id": "m", "data": [DATUM], "loss_fn": "cross_entropy"}
    sent = {**body, "data": list(body["data"])}
    req = ForwardBackwardRequest.model_validate(body)
    assert body == sent
    assert req.forward_backward_input is not None and req.forward_backward_input.loss_fn == "cross_entropy"
    assert len(req.forward_backward_input.data) == 1
