"""A datum's `target_tokens` hold token ids, ints at or above 0, on both arrivals: a JSON body carries them as a
list, a proto body as an array of the tensor's dtype. verl's and automodel's converters read them with
torch.long, which takes 2.5 as token 2 and leaves -4 to index outside the logits."""
import json

import numpy as np
import pytest

from tinkercloud.training.models.requests import ForwardBackwardRequest, refuse_non_token_targets
from tinkercloud.training.proto import tinker_public_pb2 as pb
from tinkercloud.training.proto.request_conv import parse_forward_backward_request

TOKENS = [1, 2, 3]


def _json_datums(targets: list):
    datum = {"model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS}]},
             "loss_fn_inputs": {"target_tokens": {"data": targets, "dtype": "int64", "shape": [len(targets)]}}}
    body = json.dumps({"model_id": "m", "forward_backward_input": {"data": [datum], "loss_fn": "cross_entropy"}})
    return ForwardBackwardRequest.model_validate_json(body).forward_backward_input.data


def _proto_datums(targets: np.ndarray, dtype: int):
    message = pb.ForwardBackwardRequest(model_id="m", loss_fn="cross_entropy")
    datum = message.data.add()
    datum.model_input.add().encoded_text.tokens = np.asarray(TOKENS, dtype=np.int32).tobytes()
    datum.loss_fn_inputs["target_tokens"].CopyFrom(pb.Tensor(dtype=dtype, shape=[len(targets)], dense=targets.tobytes()))
    request, _ = parse_forward_backward_request(message.SerializeToString())
    data = ForwardBackwardRequest.model_validate(request).forward_backward_input.data
    assert isinstance(data[0].loss_fn_inputs["target_tokens"].values, np.ndarray), \
        "the proto body's tensors are lists again: this test no longer covers two arrivals"
    return data


@pytest.mark.parametrize("bad", [-4, 2.5, 7.0, True, "7", None])
def test_a_json_target_that_is_not_a_token_id_is_refused_naming_it(bad):
    """torch.long took 2.5 and 7.0 as tokens 2 and 7 and True as token 1, and -4 failed the pass's gather;
    a check for negatives alone passes the floats, one for floats alone passes -4, and a None sentinel
    passed None."""
    with pytest.raises(ValueError, match=rf"loss_fn_inputs\['target_tokens'\] of datum 0 holds {bad!r}, not a token id"):
        refuse_non_token_targets(_json_datums([2, bad, 3]))


def test_a_json_null_target_does_not_mask_a_later_bad_value():
    """Returning None from _not_a_token_id to mean 'clean' accepted null and stopped checking before -1."""
    with pytest.raises(
        ValueError,
        match=r"loss_fn_inputs\['target_tokens'\] of datum 0 holds None, not a token id \(an int >= 0\)",
    ):
        refuse_non_token_targets(_json_datums([None, -1]))


def test_a_proto_target_below_0_is_refused_naming_it():
    """A check that reads lists only passes the proto arrival's int64 array."""
    with pytest.raises(ValueError, match=r"holds -1, not a token id"):
        refuse_non_token_targets(_proto_datums(np.asarray([2, -1, 3], dtype=np.int64), pb.DTYPE_INT64))


def test_a_proto_target_tensor_of_floats_is_refused():
    """A float32 tensor arrives as a float array: its 2.5 was token 2."""
    with pytest.raises(ValueError, match=r"holds 'a float32 tensor', not a token id"):
        refuse_non_token_targets(_proto_datums(np.asarray([2.0, 2.5, 3.0], dtype=np.float32), pb.DTYPE_FLOAT32))


def test_token_ids_from_0_up_and_a_datum_without_targets_are_accepted():
    """A bound of `> 0` refuses token 0; an RL datum may carry no target_tokens."""
    refuse_non_token_targets(_json_datums([0, 5, 151935]))
    refuse_non_token_targets(_proto_datums(np.asarray([0, 5, 3], dtype=np.int64), pb.DTYPE_INT64))
    body = json.dumps({"model_id": "m", "forward_backward_input": {"loss_fn": "importance_sampling", "data": [
        {"model_input": {"tokens": TOKENS}, "loss_fn_inputs": {"advantages": {"data": [1.0] * 3}}}]}})
    refuse_non_token_targets(ForwardBackwardRequest.model_validate_json(body).forward_backward_input.data)
