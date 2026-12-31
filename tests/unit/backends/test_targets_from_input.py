"""nemo_rl, miles and verl train on `model_input` with the last target appended: at every position but the last, the
token they train and score is the input's next one. A `target_tokens` entry that differed from it was dropped, so a
client that asked for 42 where the input goes on with 7 trained 7 and got 7's logprob back. The pass is refused
instead, before it is queued, and only where the dropped target would have counted.

The check is the same for the three, so most cases post to one; the last test holds each backend to its converter."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from tests.datums import ce_datum, rl_datum
from tinkercloud.training.backends.automodel.converter import convert_request
from tinkercloud.training.backends.base import BackendHandle
from tinkercloud.training.backends.factory import BackendFactory
from tinkercloud.training.backends.miles.converter import MilesDataConverter
from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter
from tinkercloud.training.backends.verl.converter import VerlDataConverter
from tinkercloud.training.models.requests import Datum, TensorData
from tinkercloud.training.routers.training import _submit_pass
from tinkercloud.training.services.training_service import TrainingService
from tinkercloud.training.utils import helpers

INPUT = [5, 6, 7, 8]
SHIFTED = [6, 7, 8, 9]
ASKS_42 = [6, 42, 8, 9]   # position 1, where the input goes on with 7
AT_1 = [0.0, 1.0, 0.0, 0.0]
NOT_AT_1 = [1.0, 0.0, 1.0, 1.0]
LOGPROBS = [-1.0] * 4
CONVERTERS = {"nemo_rl": NemoRLDataConverter, "miles": MilesDataConverter, "verl": VerlDataConverter}


@pytest.fixture(autouse=True)
def named_engine(monkeypatch):
    monkeypatch.setattr(helpers, "_ENGINE_NAME", "e")   # request ids are minted by a named engine


def _submit(queued, backend_type, data, loss_fn="cross_entropy", forward_only=False):
    """Post `data` to the router's own submit on the backend's class; the operations it queues go into `queued`."""
    def create_task(*, request_id, operation, **_):
        queued.append(operation)
        return request_id

    backend = object.__new__(BackendFactory.backend_class(backend_type))   # its declarations; no runtime is started
    _submit_pass(forward_only=forward_only, model_id="m", seq_id=None, payload={}, body_bytes=0,
                 batch=SimpleNamespace(data=data, loss_fn=loss_fn, loss_fn_config=None),
                 service=TrainingService(backend=backend),
                 training_clients={"m": {"backend_handle": BackendHandle(model_id="m", backend_type=backend_type)}},
                 task_manager=SimpleNamespace(create_task=create_task))


def _queued(*args, **kwargs):
    queued = []
    _submit(queued, *args, **kwargs)
    return queued


def _refusal(*args, **kwargs):
    """The detail of the 400. A check that came after create_task would refuse a pass that runs all the same."""
    queued = []
    with pytest.raises(HTTPException) as refused:
        _submit(queued, *args, **kwargs)
    assert refused.value.status_code == 400 and queued == []
    return refused.value.detail


@pytest.mark.parametrize("weights,forward_only", [
    pytest.param(AT_1, True, id="forward"),   # its logprobs are the wrong token's too
    pytest.param([0.0, -0.5, 0.0, 0.0], False, id="negative-weight"),   # a custom loss's gradient, of either sign
])
def test_a_target_the_backend_would_not_train_is_refused_naming_it(weights, forward_only):
    """The pass ran, trained 7 and returned 7's logprob as 42's. A check of the first datum alone misses this one."""
    error = _refusal("nemo_rl", [ce_datum(INPUT, SHIFTED), ce_datum(INPUT, ASKS_42, weights)], forward_only=forward_only)
    assert "'target_tokens[1] of datum 1 is 42 where model_input goes on with 7'" in error, error
    assert error.endswith("this backend trains and scores the input's next token: set weights to 0 there"), error


@pytest.mark.parametrize("loss_fn,forward_only,datum", [
    # the cookbook's rl_loop sends target 0, logprob 0 and advantage 0 at the prompt's positions
    pytest.param("importance_sampling", False, rl_datum(INPUT, [0, 0, 8, 9], LOGPROBS, [0.0, 0.0, 1.0, 1.0]),
                 id="rl-zero-padded-prompt"),
    # a supervised datum with a masked position: its target is trained nowhere, so nothing is lost
    pytest.param("cross_entropy", False, ce_datum(INPUT, ASKS_42, NOT_AT_1), id="weight-0"),
    # forward_backward_custom's first pass: the SDK fills in weights of 0 where the datum has none
    pytest.param("cross_entropy", True, ce_datum(INPUT, [0, 0, 8, 9], [0.0] * 4), id="custom-loss-forward"),
    # an RL datum may leave its targets out: reading them raises, a 500
    pytest.param("importance_sampling", False, Datum.model_validate({
        "model_input": {"tokens": INPUT}, "loss_fn_inputs": {"advantages": {"data": AT_1}}}), id="no-targets"),
])
def test_a_datum_whose_counting_targets_follow_the_input_still_runs(loss_fn, forward_only, datum):
    """Comparing every position would refuse recipes that train correctly."""
    assert _queued("nemo_rl", [datum], loss_fn, forward_only) == ["forward" if forward_only else "forward_backward"]


def test_every_position_counts_when_no_weights_are_sent():
    """nemo_rl trains such a datum at every position; reading absent weights as 0 lets the dropped target through."""
    datum = ce_datum(INPUT, ASKS_42)
    del datum.loss_fn_inputs["weights"]
    assert "target_tokens[1] of datum 0 is 42" in _refusal("nemo_rl", [datum])


def test_shorter_advantages_count_from_the_end():
    """nemo_rl aligns a response-length input to the end of the sequence. Read from the start, these two would weigh
    the padded prompt, refusing a datum that trains correctly, and miss the response's custom target."""
    assert _queued("nemo_rl", [rl_datum(INPUT, [0, 0, 8, 9], LOGPROBS, [1.0, 1.0])], "ppo") == ["forward_backward"]
    assert "target_tokens[2] of datum 0 is 42" in _refusal(
        "nemo_rl", [rl_datum(INPUT, [0, 0, 42, 9], LOGPROBS, [1.0, 1.0])], "ppo")


def test_targets_that_arrived_in_a_proto_body_are_compared():
    """They are an array, which `==` compares element by element: used as one truth value it raises, and the request
    is a 500."""
    def from_proto(targets):
        datum = ce_datum(INPUT, SHIFTED)
        datum.loss_fn_inputs = {name: TensorData(data=np.asarray(values, dtype)) for name, values, dtype in
                                (("target_tokens", targets, np.int64), ("weights", [1.0] * 4, np.float32))}
        return datum

    assert _queued("verl", [from_proto(SHIFTED)]) == ["forward_backward"]
    assert "target_tokens[1] of datum 0 is 42" in _refusal("verl", [from_proto(ASKS_42)])


def test_the_first_differing_target_is_the_one_named():
    """The comparison runs from the end; naming the last one found sends the client to fix its targets one by one."""
    assert "target_tokens[0] of datum 0 is 41" in _refusal("miles", [ce_datum(INPUT, [41, 42, 43, 9])])


def test_an_image_takes_its_positions_and_has_no_next_token_to_compare():
    """nemo_rl expands an image chunk to `expected_tokens` placeholders. Leaving the image out would compare the text
    after it with the wrong targets, and refuse every vision datum."""
    def vision(targets):
        datum = ce_datum(INPUT, targets, [1.0] * 6)
        datum.model_input = type(datum.model_input).model_validate({"chunks": [
            {"tokens": [5, 6]}, {"type": "image", "expected_tokens": 2}, {"tokens": [7, 8]}]})
        return datum

    assert _queued("nemo_rl", [vision([6, 0, 0, 7, 8, 9])]) == ["forward_backward"]
    assert "target_tokens[4] of datum 0 is 42 where model_input goes on with 8" in _refusal(
        "nemo_rl", [vision([6, 0, 0, 7, 42, 9])])


def test_verl_trains_a_custom_target_sent_as_n_1_and_its_refusal_says_so():
    """verl passes [N, K] targets to its cross_entropy as they were sent. The refusal must not cover them, and must not
    name the way out where there is none: under an RL loss, or on nemo_rl and miles, [N, 1] is refused too."""
    as_n_1 = ce_datum(INPUT, ASKS_42, AT_1)
    for tensor in as_n_1.loss_fn_inputs.values():
        tensor.shape = [4, 1]
    assert _queued("verl", [as_n_1]) == ["forward_backward"]
    assert _refusal("verl", [ce_datum(INPUT, ASKS_42, AT_1)]).endswith(
        ": set weights to 0 there, or send every datum's target_tokens and weights in shape [N, 1] to train them as sent")
    assert _refusal("verl", [rl_datum(INPUT, ASKS_42, LOGPROBS, AT_1)], "ppo").endswith(": set advantages to 0 there")


@pytest.mark.parametrize("backend_type,loss_fn", [
    *((backend_type, loss_fn) for backend_type in CONVERTERS for loss_fn in ("cross_entropy", "importance_sampling")),
    ("automodel", "cross_entropy"),
])
def test_a_custom_target_is_refused_exactly_where_the_converter_drops_it(backend_type, loss_fn, monkeypatch):
    """Ties the declaration to the converter, which has a path of its own for each loss family: one that starts passing
    the sent targets on must stop refusing them. automodel's reads them; declared like the three, it would refuse what
    it trains."""
    if "nemo_rl.distributed.batched_data_dict" not in sys.modules:   # the converter needs the batch's dict interface only
        monkeypatch.setitem(sys.modules, "nemo_rl.distributed.batched_data_dict", SimpleNamespace(BatchedDataDict=dict))
    supervised = loss_fn == "cross_entropy"
    custom = ce_datum(INPUT, ASKS_42, AT_1) if supervised else rl_datum(INPUT, ASKS_42, LOGPROBS, AT_1)
    if backend_type == "automodel":
        batch = convert_request([custom], loss_fn)
    else:   # miles tells supervised from RL by debug_train_only
        batch = CONVERTERS[backend_type]().forward_backward_to_backend(
            [custom], loss_fn, SimpleNamespace(debug_train_only=supervised))
    if "42" in repr(batch):
        assert _queued(backend_type, [custom], loss_fn) == ["forward_backward"]
    else:
        _refusal(backend_type, [custom], loss_fn)
