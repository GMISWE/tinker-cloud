"""A `forward_backward` reports the loss of its pass as `loss:sum`, the sum over the call's datums, as
automodel and verl do: the SDK adds the chunks' values, so a call of any size reads the same."""
import pytest

from .conftest import make_datum


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=4)


def minus_logprob_sum(result):
    return -sum(float(sum(o["logprobs"].data)) for o in result.loss_fn_outputs)


@pytest.mark.parametrize("datums", [
    [list(range(20, 27))],
    [list(range(20, 27)), list(range(30, 39)), list(range(40, 45))],
], ids=["one", "unequal_lengths"])
def test_loss_sum_is_the_sum_over_the_datums(model, datums):
    """The fake backend reported `loss:mean`, a mean over each datum's tokens and then over the datums:
    a client read another key and another scale than on a GPU backend."""
    result = model.forward_backward([make_datum(t) for t in datums], "cross_entropy").result()
    assert result.metrics["loss:sum"] == pytest.approx(minus_logprob_sum(result))
    assert "loss:mean" not in result.metrics


def test_the_chunks_of_a_call_add_up(model):
    """The one case of more than one chunk: what the client reads for a large call is the SDK's sum of
    the chunks' values, and it is still the sum over every datum of the call."""
    chunk_len = model.holder._client_config.fwdbwd_max_chunk_len
    batch = [make_datum([1, 2, 3])] * chunk_len + [make_datum(list(range(50, 61)))]
    result = model.forward_backward(batch, "cross_entropy").result()
    assert len(result.loss_fn_outputs) == chunk_len + 1
    assert result.metrics["loss:sum"] == pytest.approx(minus_logprob_sum(result))
