"""NemoRLDataConverter on synthetic wire datums: batched shapes, variable lengths, the deferred result."""
import importlib.util
import sys
from types import SimpleNamespace

import pytest

from tinkercloud.training.models.requests import ModelInput
from tests.datums import ce_datum, make_synthetic_batch, make_synthetic_datum, rl_datum

HAS_NEMO_RL = importlib.util.find_spec("nemo_rl") is not None


@pytest.fixture
def cpu_converter(monkeypatch):
    from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter
    if not HAS_NEMO_RL:
        # Conversion only needs the dict interface, not NeMo's distributed methods.
        monkeypatch.setitem(sys.modules, "nemo_rl.distributed.batched_data_dict",
                            SimpleNamespace(BatchedDataDict=dict))
    return NemoRLDataConverter()


@pytest.mark.parametrize("field,count", [
    ("target_tokens", 0), ("target_tokens", 2), ("target_tokens", 4),
    ("weights", 0), ("weights", 2), ("weights", 4),
])
def test_sft_rejects_mismatched_lengths(cpu_converter, field, count):
    datum = ce_datum([10, 20, 30], [20, 30, 40], [1.0, 1.0, 1.0])
    datum.loss_fn_inputs[field].values = [1] * count
    with pytest.raises(ValueError, match=f"datum 1: {field} has {count} entries for 3 tokens"):
        cpu_converter.forward_backward_to_backend([ce_datum([1]), datum], "cross_entropy", {})


@pytest.mark.parametrize("field,column", [
    ("advantages", "advantages"), ("logprobs", "prev_logprobs"),
    ("ref_logprobs", "reference_policy_logprobs"), ("rollout_log_probs", "generation_logprobs"),
])
@pytest.mark.parametrize("targets,overlong", [
    pytest.param([20, 30, 40], 4, id="shifted"),
    pytest.param([20, 30, 40, 50, 60], 5, id="extra-target-ids"),
    pytest.param([], 4, id="empty-targets"),
    pytest.param(None, 4, id="no-targets"),
])
def test_rl_bounds_follow_the_rebuilt_sequence(cpu_converter, field, column, targets, overlong):
    """Extra target IDs cannot raise the bound; an empty target tensor cannot lower it."""
    datum = rl_datum([10, 20, 30], targets or [], [-1.0] * 3, [1.0] * 3,
                     ref_logprobs=[-1.0] * 3, rollout_log_probs=[-1.0] * 3)
    if targets is None:
        del datum.loss_fn_inputs["target_tokens"]

    datum.loss_fn_inputs[field].values = [0.25, 0.5, 0.75]
    out = cpu_converter.forward_backward_to_backend([datum], "importance_sampling", {})
    tokens = [10, 20, 30] + (targets[-1:] if targets else [])
    assert out["input_ids"].tolist() == [tokens]
    assert out[column].tolist() == [[0.0, 0.25, 0.5, 0.75] if targets else [0.25, 0.5, 0.75]]

    datum.loss_fn_inputs[field].values = [0.5] * overlong
    unit = "target positions" if targets else "tokens"
    with pytest.raises(ValueError, match=f"datum 0: {field} has {overlong} entries for 3 {unit}"):
        cpu_converter.forward_backward_to_backend([datum], "importance_sampling", {})


@pytest.mark.parametrize("model_input", [
    {"tokens": [10, 20, 30]},
    {"input_ids": [10, 20, 30]},
    {"chunks": [{"tokens": [10]}, {"tokens": [20, 30]}]},
])
def test_sft_preserves_weights_and_batch_padding(cpu_converter, model_input):
    datum = ce_datum([10, 20, 30], [20, 30, 40], [0.0, 0.5, -0.25])
    datum.model_input = ModelInput.model_validate(model_input)
    result = cpu_converter.forward_backward_to_backend(
        [datum, ce_datum([50], [60], [1.0])], "cross_entropy", {},
    )
    assert result["input_ids"].tolist() == [[10, 20, 30, 40], [50, 60, 0, 0]]
    assert result["input_lengths"].tolist() == [4, 2]
    assert result["token_mask"].tolist() == [[0.0, 0.0, 0.5, -0.25], [0.0, 1.0, 0.0, 0.0]]
    assert result["sample_mask"].tolist() == [1.0, 1.0]


def test_sft_without_target_tokens_is_excluded(cpu_converter):
    """Missing target_tokens still excludes the sample: the last target is unknowable. Missing weights
    used to become an all-ones mask and train every position."""
    datum = ce_datum([10, 20, 30], [20, 30, 40], [0.5, 1.0, 0.0])
    del datum.loss_fn_inputs["target_tokens"]
    result = cpu_converter.forward_backward_to_backend([datum], "cross_entropy", {})
    assert result["input_lengths"].tolist() == [3]
    assert result["sample_mask"].tolist() == [0.0]


def test_sft_without_weights_is_refused(cpu_converter):
    """The converter filled an all-ones mask and trained every position."""
    datum = ce_datum([10, 20, 30], [20, 30, 40], [0.5, 1.0, 0.0])
    del datum.loss_fn_inputs["weights"]
    with pytest.raises(ValueError, match="datum 0: weights is missing"):
        cpu_converter.forward_backward_to_backend([datum], "cross_entropy", {})


@pytest.mark.parametrize("missing", ["logprobs", "advantages"])
def test_rl_without_a_required_field_is_refused(cpu_converter, missing):
    """A missing logprobs tensor stayed zeros in prev_logprobs."""
    datum = rl_datum([10, 20, 30], [20, 30, 40], [-1.0] * 3, [1.0] * 3)
    del datum.loss_fn_inputs[missing]
    with pytest.raises(ValueError, match=f"datum 0: {missing} is missing"):
        cpu_converter.forward_backward_to_backend([datum], "importance_sampling", {})


@pytest.mark.parametrize("count", [3, 4, 5])
def test_sft_counts_expanded_image_tokens(cpu_converter, count):
    datum = ce_datum([10, 20], [0, 0, 20, 30], [0.0] * count)
    datum.model_input = ModelInput.model_validate({"chunks": [
        {"tokens": [10]}, {"type": "image", "expected_tokens": 2}, {"tokens": [20]},
    ]})
    image_preprocessor = SimpleNamespace(image_token_id=99)
    if count != 4:
        with pytest.raises(ValueError, match=f"datum 0: weights has {count} entries for 4 tokens"):
            cpu_converter.forward_backward_to_backend(
                [datum], "cross_entropy", {}, image_preprocessor=image_preprocessor,
            )
    else:
        result = cpu_converter.forward_backward_to_backend(
            [datum], "cross_entropy", {}, image_preprocessor=image_preprocessor,
        )
        assert result["input_ids"].tolist() == [[10, 99, 99, 20, 30]]
        assert result["input_lengths"].tolist() == [5]


@pytest.mark.parametrize("forward_only", [True, False], ids=["forward", "rl"])
@pytest.mark.parametrize("targets", [
    pytest.param([20, 30, 40], id="shifted"),
    pytest.param([], id="empty-targets"),
    pytest.param(None, id="no-targets"),
])
def test_mask_cannot_exceed_its_sequence(cpu_converter, forward_only, targets):
    if forward_only:
        convert, args = cpu_converter.forward_to_backend, ({},)
    else:
        convert, args = cpu_converter.forward_backward_to_backend, ("importance_sampling", {})

    longer = rl_datum([50, 60, 70, 80], [60, 70, 80, 90], [-1.0] * 4, [1.0] * 4)
    full = rl_datum([10, 20, 30], targets or [], [-1.0] * 3, [1.0] * 3, mask=[1.0, 0.0, 1.0])
    short = rl_datum([10, 20, 30], targets or [], [-1.0] * 3, [1.0] * 3, mask=[1.0, 0.0])
    no_mask = rl_datum([10, 20, 30], targets or [], [-1.0] * 3, [1.0] * 3)
    if targets is None:
        for datum in (full, short, no_mask):
            del datum.loss_fn_inputs["target_tokens"]

    out = convert([longer, full, short, no_mask], *args)
    seq_len = 4 if targets else 3
    assert out["input_lengths"].tolist() == [5, seq_len, seq_len, seq_len]
    assert out["token_mask"].tolist() == [
        [1.0] * 5,
        [0.0, 1.0, 0.0, 1.0, 0.0] if targets else [1.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0] if targets else [0.0, 1.0, 0.0, 0.0, 0.0],
        [1.0] * seq_len + [0.0] * (5 - seq_len),
    ]

    full.loss_fn_inputs["mask"].values = [0.0, 1.0, 0.0, 1.0]
    unit = "target positions" if targets else "tokens"
    with pytest.raises(ValueError, match=f"datum 1: mask has 4 entries for 3 {unit}"):
        convert([longer, full], *args)


@pytest.mark.skipif(not HAS_NEMO_RL, reason="NeMo RL not installed")
class TestNemoRLDataConverter:
    """Test NemoRLDataConverter with synthetic data."""

    @pytest.fixture
    def converter(self):
        from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter
        return NemoRLDataConverter()

    def test_forward_to_backend_shapes(self, converter):
        data = make_synthetic_batch(batch_size=4, seq_len=128)
        config = {}
        result = converter.forward_to_backend(data, config)

        assert "input_ids" in result
        assert "input_lengths" in result
        assert "token_mask" in result
        assert result["input_ids"].shape[0] == 4  # batch size
        assert result["input_ids"].shape[1] == 128  # max seq len

    def test_forward_backward_to_backend_shapes(self, converter):
        data = make_synthetic_batch(batch_size=4, seq_len=128)
        config = {}
        result = converter.forward_backward_to_backend(data, "importance_sampling", config)

        expected_keys = {
            "input_ids", "input_lengths", "token_mask",
            "advantages", "prev_logprobs", "generation_logprobs",
            "reference_policy_logprobs", "sample_mask",
        }
        assert expected_keys.issubset(set(result.keys()))
        assert result["input_ids"].shape == (4, 128)
        assert result["sample_mask"].shape == (4,)
        assert result["sample_mask"].sum().item() == 4.0

    def test_forward_backward_empty_data(self, converter):
        result = converter.forward_backward_to_backend([], "importance_sampling", {})
        assert result["input_ids"].shape[0] == 0

    def test_variable_length_sequences(self, converter):
        data = [
            make_synthetic_datum(seq_len=64, response_len=32),
            make_synthetic_datum(seq_len=128, response_len=64),
        ]
        result = converter.forward_backward_to_backend(data, "importance_sampling", {})
        assert result["input_ids"].shape == (2, 128)
        assert result["input_ids"][0, 65:].sum().item() == 0
