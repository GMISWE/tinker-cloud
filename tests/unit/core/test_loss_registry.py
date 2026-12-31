"""core.loss_registry validation and the service-level backend support check."""
import asyncio

import pytest

from tinkercloud.training.core import loss_registry
from tinkercloud.training.backends.base import BackendHandle, TrainingBackend, UnsupportedFeatureError
from tinkercloud.training.services.training_service import TrainingService


@pytest.mark.parametrize("name", sorted(loss_registry.LOSS_FNS))
def test_every_name_accepts_empty_config(name):
    loss_registry.validate(name, None)
    loss_registry.validate(name, {})


def test_unknown_name_rejected():
    with pytest.raises(ValueError, match="Unknown loss_fn"):
        loss_registry.validate("ppo_loss", None)


@pytest.mark.parametrize("name,cfg", [
    ("cross_entropy", {"beta": 1.0}),
    ("importance_sampling", {"clip_low_threshold": 0.9}),
    ("ppo", {"beta": 0.1}),
    ("dro", {"clip_low_threshold": 0.9}),
])
def test_disallowed_key_rejected(name, cfg):
    with pytest.raises(ValueError, match="not valid for"):
        loss_registry.validate(name, cfg)


def test_clip_thresholds_bracket_one():
    loss_registry.validate("ppo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2})
    with pytest.raises(ValueError, match="clip thresholds"):
        loss_registry.validate("cispo", {"clip_low_threshold": 1.1})
    with pytest.raises(ValueError, match="must be a number"):
        loss_registry.validate("ppo", {"clip_low_threshold": "0.8"})


def test_clip_thresholds_defaults():
    assert loss_registry.clip_thresholds("ppo", None) == (0.8, 1.2)
    assert loss_registry.clip_thresholds("ppo", {"clip_high_threshold": 1.3}) == (0.8, 1.3)
    assert loss_registry.clip_thresholds("cispo", None) == (0.0, 4.0)
    assert loss_registry.clip_thresholds("cispo", {"clip_low_threshold": 0.5}) == (0.5, 4.0)


class _Stub(TrainingBackend):
    SUPPORTED_LOSS_FNS = frozenset({"cross_entropy"})

    def __init__(self):
        self.calls = []

    async def create_model(self, *a, **k): ...
    async def forward(self, handle, data, loss_fn, loss_fn_config=None):
        self.calls.append(("forward", loss_fn, loss_fn_config)); return {"loss_fn_outputs": [], "metrics": {}}
    async def forward_backward(self, handle, data, loss_fn, loss_fn_config=None):
        self.calls.append(("fb", loss_fn, loss_fn_config)); return {"loss_fn_outputs": [], "metrics": {}}
    async def apply_optimizer_step(self, handle, learning_rate=None, adam_params=None): ...
    async def update_inference_weights(self, handle): ...
    async def save_checkpoint(self, handle, checkpoint_path, step_id=None): ...
    async def load_checkpoint(self, handle, checkpoint_path): ...
    async def delete_model(self, handle): ...
    async def get_logprobs(self, handle, data): ...
    async def sample(self, handle, request_id, prompt_tokens, num_samples, sampling_params=None,
                     prompt_logprobs=False, pinned_version=None): ...
    async def prepare_for_generation(self, handle): ...


def test_service_rejects_unsupported_loss_before_backend_call():
    stub = _Stub()
    svc = TrainingService(backend=stub)
    ci = {"backend_handle": BackendHandle(model_id="m", backend_type="stub")}
    with pytest.raises(UnsupportedFeatureError, match="ppo"):
        asyncio.run(svc.forward_backward("m", [], "ppo", ci, loss_fn_config={"clip_low_threshold": 0.9}))
    assert stub.calls == []
    asyncio.run(svc.forward_backward("m", [], "cross_entropy", ci))
    asyncio.run(svc.forward("m", [], "cross_entropy", ci, loss_fn_config=None))
    assert stub.calls == [("fb", "cross_entropy", None), ("forward", "cross_entropy", None)]


def test_nk_targets_are_refused_under_a_loss_that_reads_one_target():
    """A backend may read [N, K] under cross_entropy and one target per position under ppo:
    the refusal follows the loss function."""
    from tinkercloud.training.models.requests import Datum

    def datum(shape):
        count = shape[0] * (shape[1] if len(shape) > 1 else 1)
        return Datum.model_validate({"model_input": {"tokens": [1, 2]}, "loss_fn_inputs": {
            "target_tokens": {"data": [3] * count, "shape": shape}}})

    stub = _Stub()
    stub.NK_TARGET_LOSS_FNS = frozenset({"cross_entropy"})
    svc = TrainingService(backend=stub)
    svc.check_target_rank([datum([2, 4])], "cross_entropy")
    svc.check_target_rank([datum([2])], "ppo")
    with pytest.raises(UnsupportedFeatureError, match=r"target_tokens of rank 2 .* under ppo"):
        svc.check_target_rank([datum([2, 4])], "ppo")


def test_registry_rejects_text_on_a_numeric_key():
    with pytest.raises(ValueError, match="must be a number"):
        loss_registry.validate("ppo", {"clip_low_threshold": "0.8"})
    loss_registry.validate("ppo", {"clip_low_threshold": 0.8})


@pytest.mark.parametrize("loss_fn,fields", [
    ("cross_entropy", ("target_tokens", "weights")),
    ("importance_sampling", ("logprobs", "advantages")),
    ("ppo", ("logprobs", "advantages")),
    ("cispo", ("logprobs", "advantages")),
    ("gspo", ("logprobs", "advantages")),
])
def test_a_missing_training_input_in_a_later_datum_is_not_a_zero_default(loss_fn, fields):
    """Validate every row without mistaking zero masks for absent inputs or requiring RL targets."""
    from tinkercloud.training.models.requests import Datum

    service = TrainingService(_Stub())
    valid = Datum.model_validate({
        "model_input": {"tokens": [1, 2]},
        "loss_fn_inputs": {name: {"data": [0, 0], "shape": [2]} for name in fields},
    })
    service.check_loss_inputs([valid], loss_fn)
    for name in fields:
        incomplete = valid.model_copy(update={"loss_fn_inputs": {
            key: value for key, value in valid.loss_fn_inputs.items() if key != name}})
        with pytest.raises(ValueError, match=f"datum 1: {loss_fn}.*{name}"):
            service.check_loss_inputs([valid, incomplete], loss_fn)
    assert set(valid.loss_fn_inputs) == set(fields)
