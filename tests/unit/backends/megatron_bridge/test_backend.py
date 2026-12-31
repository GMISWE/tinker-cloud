"""
Harness tests for the classification backend (feature 004).

GPU-free. Covers:
- BackendFactory creates MegatronBridgeBackend.
- NeMo2ClassificationDataConverter produces the evo2_classifier
  {input_ids, pool_mask, labels} batch for toy seq-cls Datums.
- Generation methods (sample / get_logprobs / update_inference_weights /
  prepare_for_generation) raise BackendError.

See specs/004-bionemo-classification/plan.md.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tinkercloud.training.backends.base import BackendError, UnsupportedFeatureError
from tinkercloud.training.models.requests import Datum, LoraConfig, ParallelismConfig
from tinkercloud.training.services.training_service import TrainingService
from tinkercloud.training.backends.factory import BackendFactory
from tinkercloud.training.backends.megatron_bridge.backend import (
    MegatronBridgeBackend,
    MegatronBridgeHandle,
)
from tinkercloud.training.backends.megatron_bridge.converter import (
    PAD_TOKEN_ID,
    NeMo2ClassificationDataConverter,
)
from tinkercloud.training.backends.objectives import (
    CLASSIFICATION_CE,
    Objective,
    is_classification,
)


def _datum(tokens, labels):
    return Datum.model_validate({
        "model_input": {"tokens": tokens},
        "loss_fn_inputs": {"labels": {"data": labels}},
    })


# --- factory ---------------------------------------------------------------

def test_factory_creates_megatron_bridge():
    assert isinstance(
        BackendFactory.create("megatron_bridge"), MegatronBridgeBackend
    )


def test_factory_unknown_lists_new_backends():
    with pytest.raises(ValueError, match="megatron_bridge"):
        BackendFactory.create("does_not_exist")


# --- objectives ------------------------------------------------------------

def test_objectives():
    assert CLASSIFICATION_CE == "classification_ce"
    assert not is_classification(Objective.LANGUAGE_MODELING)
    assert is_classification(Objective.SEQUENCE_CLASSIFICATION)
    assert is_classification("token_classification")


# --- converter -------------------------------------------------------------

def test_seq_cls_batch_shapes():
    conv = NeMo2ClassificationDataConverter()
    data = [_datum([5, 6, 7], [1]), _datum([8, 9], [0])]
    batch = conv.forward_backward_to_backend(data, CLASSIFICATION_CE, {"num_labels": 2, "seq_length": 3})
    assert tuple(batch["input_ids"].shape) == (2, 3)
    assert tuple(batch["pool_mask"].shape) == (2, 3)
    assert batch["labels"].tolist() == [1, 0]                 # [B]
    # pool_mask marks real length; sample 1 has 2 real tokens + 1 pad.
    assert batch["pool_mask"][1].tolist() == [1.0, 1.0, 0.0]
    assert batch["input_ids"][1].tolist() == [8, 9, PAD_TOKEN_ID]


@pytest.mark.parametrize("loss_fn", ["cross_entropy", CLASSIFICATION_CE])
def test_classification_training_requires_labels_not_language_model_targets_or_weights(loss_fn):
    """The cross_entropy alias must still accept a classifier datum at the queue boundary."""
    service = TrainingService(MegatronBridgeBackend())
    service.check_loss_inputs([_datum([5, 6, 7], [0])], loss_fn)
    missing = Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": {}})
    with pytest.raises(ValueError, match=f"datum 0: {loss_fn}.*labels"):
        service.check_loss_inputs([missing], loss_fn)


def test_fixed_seq_length_pads_and_truncates():
    conv = NeMo2ClassificationDataConverter()
    data = [_datum([5, 6, 7], [1])]
    assert batch_len(conv.forward_to_backend(data, {"seq_length": 5})) == 5
    assert batch_len(conv.forward_to_backend(data, {"seq_length": 2})) == 2


def batch_len(batch):
    return batch["input_ids"].shape[1]


def test_forward_only_without_labels():
    """Forward-only inputs may carry no labels: the batch still builds."""
    conv = NeMo2ClassificationDataConverter()
    data = [Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": {}})]
    batch = conv.forward_to_backend(data, {"seq_length": 3})
    assert batch["labels"].tolist() == [0]
    assert batch["pool_mask"][0].tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("labels", [
    None, [], [1, 0], [1.9], [True], ["1"], [[1]], [None], [float("nan")], [-1], [2],
])
def test_training_refuses_a_label_it_would_have_to_invent_cut_or_guess(labels):
    """The label is the training target. Missing, extra, fractional, non-numeric and out-of-range classes are
    refused with the datum's index; a 2-class model takes 0 and 1 only."""
    conv = NeMo2ClassificationDataConverter()
    inputs = {} if labels is None else {"labels": {"data": labels}}
    bad = Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": inputs})
    with pytest.raises(ValueError, match="datum 1: "):
        conv.forward_backward_to_backend([_datum([5, 6], [1]), bad], CLASSIFICATION_CE, {"num_labels": 2})


def test_a_whole_number_float_label_is_taken_as_that_class():
    """A converter that refuses a whole-number float class (1.0) passes every other test:
    test_seq_cls_batch_shapes builds only int classes."""
    conv = NeMo2ClassificationDataConverter()
    batch = conv.forward_backward_to_backend([_datum([5, 6, 7], [1.0]), _datum([8], [0])], CLASSIFICATION_CE,
                                             {"num_labels": 2, "seq_length": 3})
    assert batch["labels"].tolist() == [1, 0]


def test_the_backend_gives_the_converter_the_models_class_count(monkeypatch):
    """forward_backward passes handle.num_labels, so an out-of-range class never reaches the worker."""
    from tinkercloud.training.backends.megatron_bridge import backend as mb

    async def inline(ref):
        return ref

    monkeypatch.setattr(mb, "_get", inline)
    sent = []
    worker = SimpleNamespace(forward_backward=SimpleNamespace(remote=lambda batch: sent.append(batch) or batch))
    handle = MegatronBridgeHandle(model_id="m", backend_type="megatron_bridge", num_labels=2, seq_length=4,
                                  worker=worker)
    backend = MegatronBridgeBackend()
    asyncio.run(backend.forward_backward(handle, [_datum([5, 6], [1])], CLASSIFICATION_CE))
    assert sent[0]["labels"].tolist() == [1]
    with pytest.raises(ValueError, match=r"class 2 is outside \[0, 2\)"):
        asyncio.run(backend.forward_backward(handle, [_datum([5, 6], [2])], CLASSIFICATION_CE))
    assert len(sent) == 1   # the bad batch never reached the worker



def test_training_needs_the_class_count_so_a_missing_one_is_an_error_not_an_unchecked_range():
    """The backend always passes num_labels. A caller that leaves it out would otherwise get no range check and
    no way to tell: 'range not checked' must not look like 'range checked'."""
    conv = NeMo2ClassificationDataConverter()
    with pytest.raises(KeyError, match="num_labels"):
        conv.forward_backward_to_backend([_datum([5, 6], [1])], CLASSIFICATION_CE, {"seq_length": 4})
    with pytest.raises(TypeError, match="not subscriptable"):
        conv.forward_backward_to_backend([_datum([5, 6], [1])], CLASSIFICATION_CE, None)


def test_an_integer_too_large_for_a_float_is_refused_with_the_datum_index():
    """float(10**400) raises OverflowError, so a converter that calls float() before the type check refuses it
    with no datum index, or as a non-whole number; the class must reach the out-of-range check."""
    conv = NeMo2ClassificationDataConverter()
    bad = Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": {"labels": {"data": [10 ** 400]}}})
    with pytest.raises(ValueError, match=r"datum 1: class \d{20}\.\.\. \(401 digits\) is outside \[0, 2\)") as caught:
        conv.forward_backward_to_backend([_datum([5, 6], [1]), bad], CLASSIFICATION_CE, {"num_labels": 2})
    assert len(str(caught.value)) < 120   # the integer is not echoed back to the client


def test_the_error_does_not_echo_a_huge_float_back_to_the_client():
    """The float twin of the case above: a whole float that int() turns into a huge class reaches the same
    out-of-range check, and its message is cut the same way."""
    conv = NeMo2ClassificationDataConverter()
    bad = Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": {"labels": {"data": [float(10 ** 300)]}}})
    with pytest.raises(ValueError, match="datum 0: class .* is outside \\[0, 2\\)") as caught:
        conv.forward_backward_to_backend([bad], CLASSIFICATION_CE, {"num_labels": 2})
    assert len(str(caught.value)) < 120


def test_the_error_does_not_echo_a_long_label_list_back_to_the_client():
    """A client that sends per-token labels would get thousands of values echoed in the message."""
    conv = NeMo2ClassificationDataConverter()
    long = list(range(5000))
    bad = Datum.model_validate({"model_input": {"tokens": [5, 6, 7]}, "loss_fn_inputs": {"labels": {"data": long}}})
    with pytest.raises(ValueError, match=r"datum 0: .* got 5000 value\(s\)") as caught:
        conv.forward_backward_to_backend([bad], CLASSIFICATION_CE, {"num_labels": 2})
    msg = str(caught.value)
    assert len(msg) < 300   # the values stay out of the message


# --- generation methods not supported --------------------------------------

_BACKENDS = [
    (MegatronBridgeBackend, MegatronBridgeHandle, "megatron_bridge"),
]


@pytest.mark.parametrize("backend_cls,handle_cls,backend_type", _BACKENDS)
def test_generation_methods_raise(backend_cls, handle_cls, backend_type):
    backend = backend_cls()
    handle = handle_cls(model_id="m", backend_type=backend_type)

    calls = {
        "sample": backend.sample(handle, "req", [1, 2], 1),
        "get_logprobs": backend.get_logprobs(handle, []),
        "update_inference_weights": backend.update_inference_weights(handle),
        "prepare_for_generation": backend.prepare_for_generation(handle),
    }
    for name, coro in calls.items():
        with pytest.raises(BackendError, match="only valid for the language_modeling objective"):
            asyncio.run(coro)


def _fake_worker_module():
    worker = MagicMock()
    worker.ready.remote.return_value = None
    cls = MagicMock()
    cls.remote.return_value = worker
    mod = MagicMock()
    mod.MegatronBridgeWorker = cls
    return mod


def test_token_classification_is_refused_before_worker_starts():
    backend = MegatronBridgeBackend()
    config = {"architectures": ["RobertaForTokenClassification"], "num_labels": 8}
    with patch("tinkercloud.training.backends.megatron_bridge.backend.read_raw_hf_config", return_value=config):
        with pytest.raises(BackendError, match="token_classification"):
            asyncio.run(backend.create_model(
                model_id="m", request_id="r", base_model="tm", num_gpus=1,
                optimizer="adamw",
            ))


# the lora_config the create route hands the backend: every LoraConfig field, alpha None unless the client set it
LORA = LoraConfig(rank=8).model_dump()


class _Started:
    """create_model of a sequence classifier under a fake ray and worker module, keeping both for the test.
    `ready` is what awaiting the actor's setup raises (None: the setup succeeds)."""

    def __init__(self, ready=None):
        self.ray = MagicMock()
        self.ray.is_initialized.return_value = True
        self.worker_module = _fake_worker_module()
        self.ready = ready

    @property
    def worker_class(self):
        return self.worker_module.MegatronBridgeWorker

    @property
    def cfg_kwargs(self):
        """The recipe settings the latest worker was started with."""
        return self.worker_class.remote.call_args.args[0]

    def create(self, **kwargs):
        config = {"architectures": ["RobertaForSequenceClassification"], "num_labels": 3}
        with patch.dict("sys.modules", {"ray": self.ray,
                                        "tinkercloud.training.backends.megatron_bridge.worker": self.worker_module}):
            with patch("tinkercloud.training.backends.megatron_bridge.backend.read_raw_hf_config", return_value=config):
                with patch("tinkercloud.training.backends.megatron_bridge.backend._get", side_effect=self.ready):
                    return asyncio.run(MegatronBridgeBackend().create_model(
                        model_id="m", request_id="r", base_model="tm", num_gpus=1, optimizer="adamw", **kwargs))


def test_sequence_classification_is_accepted():
    handle = _Started().create(lora_config=LORA)
    assert isinstance(handle, MegatronBridgeHandle)
    assert handle.objective == Objective.SEQUENCE_CLASSIFICATION.value


@pytest.mark.parametrize("alpha, recipe_alpha", [(None, 8), (32, 32)])
def test_an_unset_alpha_is_the_rank(alpha, recipe_alpha):
    """The route's lora_config always carries alpha, None when the client sets none (the SDK never sends one),
    so lora_config.get("alpha", 32) started the recipe with lora_alpha=None."""
    started = _Started()
    started.create(lora_config=LoraConfig(rank=8, alpha=alpha).model_dump())
    assert (started.cfg_kwargs["lora_dim"], started.cfg_kwargs["lora_alpha"]) == (8, recipe_alpha)


@pytest.mark.parametrize("lora_config", [None, LoraConfig(rank=0).model_dump()], ids=["no-lora-config", "rank-0"])
def test_a_create_without_lora_is_refused_before_a_worker_starts(lora_config):
    """With no lora_config, or rank 0 (LoraConfig's "no LoRA"), the backend still trained a LoRA (rank 16, or
    rank 0), while the model's record said it was not a LoRA model."""
    started = _Started()
    with pytest.raises(BackendError, match="full fine-tuning is not served"):
        started.create(lora_config=lora_config)
    started.worker_class.remote.assert_not_called()


@pytest.mark.parametrize("parallelism", [{"tensor_parallel_size": 2}, {"pipeline_parallel_size": 2}, {"num_gpus": 4}])
def test_parallelism_the_single_gpu_worker_cannot_serve_is_refused(parallelism):
    """Any of the three fields can request more than the single GPU the worker actually uses."""
    started = _Started()
    with pytest.raises(UnsupportedFeatureError, match="parallelism_config"):
        started.create(lora_config=LORA, parallelism=ParallelismConfig(**parallelism).model_dump())
    started.worker_class.remote.assert_not_called()


@pytest.mark.parametrize("num_gpus", [None, 1])
def test_single_gpu_parallelism_starts_one_gpu_worker(num_gpus):
    """An explicit single GPU is as valid as leaving the count unset."""
    started = _Started()
    started.create(lora_config=LORA, parallelism=ParallelismConfig(num_gpus=num_gpus).model_dump())
    assert started.cfg_kwargs["tensor_model_parallel_size"] == 1


@pytest.mark.parametrize("error", [RuntimeError("setup failed"), asyncio.CancelledError()], ids=["fails", "cancelled"])
def test_a_worker_whose_start_fails_or_is_cancelled_is_killed(error):
    """create_model never killed the actor when its setup raised or the create was cancelled while it waited,
    so the actor kept the GPU Ray reserved for it for as long as anything held its handle."""
    started = _Started(ready=error)
    with pytest.raises(type(error)):
        started.create(lora_config=LORA)
    started.ray.kill.assert_called_once_with(started.worker_class.remote.return_value)
