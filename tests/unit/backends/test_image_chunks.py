"""A converter that reads text tokens only refuses an image chunk; it does not train or score on the text around it."""
import importlib.util
import sys
from types import SimpleNamespace

import pytest

from tests.datums import ce_datum, rl_datum
from tinkercloud.training.backends.megatron_bridge.converter import NeMo2ClassificationDataConverter
from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter
from tinkercloud.training.backends.verl.converter import VerlDataConverter
from tinkercloud.training.models.requests import Datum, ModelInput

HAS_NEMO_RL = importlib.util.find_spec("nemo_rl") is not None
WITH_IMAGE = {"chunks": [{"tokens": [10]}, {"type": "image", "expected_tokens": 2}, {"tokens": [20]}]}
VISION = SimpleNamespace(image_token_id=99)


@pytest.fixture(autouse=True)
def cpu_batch(monkeypatch):
    if not HAS_NEMO_RL:
        monkeypatch.setitem(sys.modules, "nemo_rl.distributed.batched_data_dict",
                            SimpleNamespace(BatchedDataDict=dict))


def _class_datum(tokens):
    return Datum.model_validate({"model_input": {"tokens": tokens}, "loss_fn_inputs": {"labels": {"data": [1]}}})


def _with_image(datum):
    datum.model_input = ModelInput.model_validate(WITH_IMAGE)
    return datum


@pytest.mark.parametrize("convert,datum,where", [
    pytest.param(lambda d: VerlDataConverter().forward_to_backend(d, {}), ce_datum([10, 20]),
                 "the verl backend", id="verl-forward"),
    pytest.param(lambda d: VerlDataConverter().forward_backward_to_backend(d, "cross_entropy", {}),
                 ce_datum([10, 20], [20, 30], [1.0, 1.0]), "the verl backend", id="verl-text-sized-targets"),
    pytest.param(lambda d: NemoRLDataConverter().forward_to_backend(d, {}), ce_datum([10, 20], [0, 0, 20, 30]),
                 "the nemo_rl backend's forward pass", id="nemo_rl-forward"),
    pytest.param(lambda d: NemoRLDataConverter().forward_backward_to_backend(
                     d, "importance_sampling", {}, image_preprocessor=VISION),
                 rl_datum([10, 20], [20, 30], [-1.0] * 2, [1.0] * 2), "the nemo_rl backend under importance_sampling",
                 id="nemo_rl-vision-model-rl-loss"),
    pytest.param(lambda d: NemoRLDataConverter().forward_backward_to_backend(d, "cross_entropy", {}),
                 ce_datum([10, 20], [20, 30], [1.0, 1.0]), "the nemo_rl backend on a text-only model",
                 id="nemo_rl-text-only-model"),
    pytest.param(lambda d: NeMo2ClassificationDataConverter().forward_to_backend(d, {"seq_length": 8}),
                 ce_datum([10, 20]), "the megatron_bridge backend", id="megatron_bridge-forward"),
    pytest.param(lambda d: NeMo2ClassificationDataConverter().forward_backward_to_backend(
                     d, "classification_ce", {"seq_length": 8, "num_labels": 2}),
                 _class_datum([10, 20]), "the megatron_bridge backend", id="megatron_bridge-forward-backward"),
])
def test_image_chunk_is_refused(convert, datum, where):
    text = _class_datum([50]) if "labels" in datum.loss_fn_inputs else ce_datum([50], [60], [1.0])
    with pytest.raises(ValueError, match=f"datum 1: image input is not served by {where}$"):
        convert([text, _with_image(datum)])
