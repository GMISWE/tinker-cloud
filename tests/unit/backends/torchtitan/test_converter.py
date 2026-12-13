"""The TorchTitan backend's converter: the wire fields as each rank's microbatch, and the ranks'
log-probabilities back to requests and data."""
import pytest
import torch

from tests.datums import ce_datum
from tinkercloud.training.backends.torchtitan.converter import convert_request, pack, per_request, rank_tokens
from tinkercloud.training.models.requests import Datum

OTHER_BACKENDS = ("automodel", "nemo_rl", "miles", "verl", "megatron_bridge", "mlx", "fake")


def rows(*data):
    return convert_request(list(data), "cross_entropy", vocab_size=1000)


def test_a_rank_gets_its_data_back_to_back_then_padding():
    """Catches a layout that pads between data, or a position that runs on across two data: the model
    would then read them as one document."""
    a = ce_datum([11, 12, 13], targets=[21, 22, 23], weights=[0.5, 1.0, 2.0])
    b = ce_datum([14, 15], targets=[24, 25], weights=[3.0, 4.0])
    c = ce_datum([16, 17, 18, 19, 20, 21], targets=[26, 27, 28, 29, 30, 31])
    packed = pack([rows(a, b, c)], num_ranks=2, context_length=12)
    first, second = packed.microbatches            # dealt in turn: a and c to rank 0, b to rank 1
    assert first["input"].tolist() == [11, 12, 13, 16, 17, 18, 19, 20, 21]
    assert first["labels"].tolist() == [21, 22, 23, 26, 27, 28, 29, 30, 31]
    assert first["weights"].tolist() == [0.5, 1.0, 2.0] + [1.0] * 6
    assert first["positions"].tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 5]
    assert first["padding_mask"].tolist() == [False] * 9
    assert first["used"].tolist() == [9]
    assert second["input"].tolist() == [14, 15, 0, 0, 0, 0, 0, 0, 0]
    assert second["labels"].tolist() == [24, 25, 0, 0, 0, 0, 0, 0, 0]
    assert second["weights"].tolist() == [3.0, 4.0, 0, 0, 0, 0, 0, 0, 0]
    assert second["padding_mask"].tolist() == [False] * 2 + [True] * 7
    assert second["positions"].tolist()[:2] == [0, 1]
    assert second["used"].tolist() == [2]
    assert packed.tokens == 11
    assert packed.spans == (((0, 0, 3), (1, 0, 2), (0, 3, 6)),)


def test_padding_positions_stay_inside_the_context():
    """Catches padding positions that continue the last datum's, or run past the context length:
    the model's position table has no entry there."""
    packed = pack([rows(ce_datum([1, 2, 3, 4]), ce_datum([5]))], num_ranks=2, context_length=12)
    assert packed.microbatches[1]["positions"].tolist() == [0, 0, 1, 2]
    packed = pack([rows(ce_datum([1] * 6), ce_datum([5]))], num_ranks=2, context_length=3)
    assert packed.microbatches[1]["positions"].tolist() == [0, 0, 1, 2, 0, 1]


@pytest.mark.parametrize("num_ranks", (2, 4))
def test_every_rank_runs_a_microbatch_of_one_length_with_fewer_data_than_ranks(num_ranks):
    """Catches a rank left with no microbatch, or a shorter one: its collectives would not line up
    with its peers'."""
    packed = pack([rows(ce_datum([7, 8, 9]))], num_ranks=num_ranks, context_length=12)
    assert len(packed.microbatches) == num_ranks
    assert {m["input"].numel() for m in packed.microbatches} == {3}
    for empty in packed.microbatches[1:]:
        assert empty["padding_mask"].all() and empty["used"].tolist() == [0] and not empty["weights"].any()
    assert rank_tokens([rows(ce_datum([7, 8, 9]))], num_ranks) == 3


def test_rank_tokens_is_the_microbatch_length_of_pack():
    """Catches an admission count that differs from the packing: a pass could then exceed the limit
    the count was checked against."""
    requests = [rows(ce_datum([1] * 5), ce_datum([2] * 9)), rows(ce_datum([3] * 4), ce_datum([4] * 2), ce_datum([5] * 7))]
    for num_ranks in (1, 2, 3):
        assert rank_tokens(requests, num_ranks) == pack(requests, num_ranks, context_length=12).microbatches[0]["input"].numel()


def test_logprobs_are_cut_back_per_request_and_datum_in_order():
    """Catches a wrong offset, and a result that follows rank order instead of the request's."""
    first = rows(ce_datum([1, 2, 3], weights=[1.0, 0.0, 2.0]), ce_datum([4, 5]))
    second = rows(ce_datum([6, 7, 8, 9]))
    packed = pack([first, second], num_ranks=2, context_length=12)
    # each rank scores a position as minus its token id
    results = per_request(packed, [-m["input"].float() for m in packed.microbatches])
    assert [[o["logprobs"]["data"] for o in r["loss_fn_outputs"]] for r in results] == [
        [[-1.0, -2.0, -3.0], [-4.0, -5.0]], [[-6.0, -7.0, -8.0, -9.0]]]
    assert results[0]["loss_fn_outputs"][0]["logprobs"] == {"data": [-1.0, -2.0, -3.0], "shape": [3], "dtype": "float32"}
    assert results[0]["loss_fn_outputs"][0]["elementwise_loss"]["data"] == [1.0, 0.0, 6.0]
    assert results[0]["loss"] == 1.0 + 6.0 + 4.0 + 5.0 and results[0]["metrics"] == {"loss:sum": 16.0}
    assert results[1]["loss"] == 30.0
    assert results[0]["loss_fn_output_type"] == "cross_entropy" and results[0]["deferred"] is False


def test_loss_is_the_weighted_sum_not_a_mean():
    """Catches a loss divided by a token or weight count."""
    packed = pack([rows(ce_datum([1, 2, 3, 4], weights=[0.5, 0.5, 0.0, 3.0]))], num_ranks=1, context_length=12)
    (result,) = per_request(packed, [torch.tensor([-2.0, -4.0, -100.0, -1.0])])
    assert result["loss"] == 0.5 * 2 + 0.5 * 4 + 3.0 * 1


def refuse(data, match, loss_fn="cross_entropy"):
    with pytest.raises(ValueError, match=match) as error:
        convert_request(data, loss_fn, vocab_size=1000)
    assert not any(name in str(error.value) for name in OTHER_BACKENDS), str(error.value)


def test_another_loss_is_refused_by_name():
    refuse([ce_datum([1])], "'importance_sampling' is not served by the torchtitan backend", "importance_sampling")


def test_another_loss_input_is_refused_by_name():
    datum = Datum.model_validate({"model_input": {"tokens": [1, 2]}, "loss_fn_inputs": {
        "target_tokens": {"data": [1, 2]}, "weights": {"data": [1, 1]}, "advantages": {"data": [1, 1]}}})
    refuse([datum], "torchtitan backend reads exactly target_tokens, weights; not read: advantages")
    missing = Datum.model_validate({"model_input": {"tokens": [1, 2]}, "loss_fn_inputs": {"target_tokens": {"data": [1, 2]}}})
    refuse([missing], "torchtitan backend reads exactly target_tokens, weights; missing weights")


def test_an_image_chunk_is_refused_by_name():
    datum = Datum.model_validate({
        "model_input": {"chunks": [{"type": "image", "data": "aGk=", "expected_tokens": 4}]},
        "loss_fn_inputs": {"target_tokens": {"data": [1]}, "weights": {"data": [1]}}})
    refuse([datum], "datum 0: image input is not served by the torchtitan backend")


def test_a_token_outside_the_vocabulary_is_refused():
    """Catches an id that reaches the GPU as an index fault: the rank would raise and the model fail."""
    refuse([ce_datum([1, 1000])], "datum 0: model_input holds a token outside the model's vocabulary of 1000")
    refuse([ce_datum([1, 2], targets=[3, -1])], "datum 0: target_tokens holds a token outside")
    refuse([ce_datum([1, 2], weights=[1.0, float("inf")])], "datum 0: weights holds a value that is not finite")
    refuse([ce_datum([1, 2], targets=[3, 4.5])], "datum 0: target_tokens holds a value that is not a whole number")
    refuse([ce_datum([1, 2], targets=[3, 2 ** 70])], "datum 0: target_tokens holds a value that is not a token id")
    rows(ce_datum([0, 999]))


def test_an_input_of_another_length_and_an_empty_request_are_refused():
    refuse([ce_datum([1, 2], weights=[1.0])], "weights has 1 entries for 2 tokens")
    refuse([], "no datums")
    refuse([ce_datum([1]), ce_datum([])], "datum 1: model_input carries no tokens")
