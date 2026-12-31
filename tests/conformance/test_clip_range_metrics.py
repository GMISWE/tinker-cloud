"""A clipped loss reports the clip range it ran with as `clip_low_threshold:unique` and
`clip_high_threshold:unique`, through the SDK; a loss with no clip range reports neither."""
import pytest

from tinkercloud.training.core.loss_registry import clip_thresholds

from .conftest import make_datum, make_rl_datum

CLIPPED = [
    ("ppo", {"clip_low_threshold": 0.9, "clip_high_threshold": 1.1}),
    ("ppo", None),
    ("cispo", {"clip_high_threshold": 2.0}),
    ("cispo", None),
    ("gspo", None),
]
DATUMS = [list(range(20, 27)), list(range(30, 39)), list(range(40, 45))]


@pytest.fixture(scope="module")
def model(service_client):
    return service_client.create_lora_training_client(base_model="fake/tiny", rank=4)


def clip_range(metrics):
    return metrics["clip_low_threshold:unique"], metrics["clip_high_threshold:unique"]


@pytest.mark.parametrize("op", ["forward_backward", "forward"])
@pytest.mark.parametrize("loss_fn, cfg", CLIPPED)
def test_a_clipped_loss_reports_the_range_it_ran_with(model, op, loss_fn, cfg):
    """The fake backend reported the range as `<key>:mean` and only the bounds the call sent, so a client
    read a different key than on a GPU backend and no default; a `forward` result held no range."""
    result = getattr(model, op)([make_rl_datum(t) for t in DATUMS], loss_fn, loss_fn_config=cfg).result()
    assert clip_range(result.metrics) == pytest.approx(clip_thresholds(loss_fn, cfg))


@pytest.mark.parametrize("op", ["forward_backward", "forward"])
@pytest.mark.parametrize("loss_fn, cfg", [("cross_entropy", None), ("importance_sampling", None), ("dro", {"beta": 0.05})])
def test_a_loss_with_no_clip_range_reports_none(model, op, loss_fn, cfg):
    """A backend that echoed every `loss_fn_config` key, or reported a default range for any loss, would
    report a `beta` key or a range that no clip used."""
    datums = [make_datum(t) if loss_fn == "cross_entropy" else make_rl_datum(t) for t in DATUMS]
    result = getattr(model, op)(datums, loss_fn, loss_fn_config=cfg).result()
    assert not [k for k in result.metrics if k.startswith(("clip_", "beta"))], dict(result.metrics)


def test_every_chunk_of_a_call_reports_the_same_range(model):
    """A call the SDK sends as two chunks: with `mean` or `sum` the SDK would weight or add the chunks'
    ranges; with `unique` it keeps the first under the key and the second under the key plus `_1`."""
    chunk_len = model.holder._client_config.fwdbwd_max_chunk_len
    cfg = {"clip_low_threshold": 0.9, "clip_high_threshold": 1.1}
    result = model.forward_backward([make_rl_datum([1, 2, 3])] * (chunk_len + 1), "ppo", loss_fn_config=cfg).result()
    assert clip_range(result.metrics) == pytest.approx((0.9, 1.1))
    assert result.metrics["clip_low_threshold:unique_1"] == pytest.approx(0.9)
    assert result.metrics["clip_high_threshold:unique_1"] == pytest.approx(1.1)
