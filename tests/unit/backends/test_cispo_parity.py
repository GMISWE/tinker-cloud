"""cispo on nemo_rl and verl equals the automodel backend's cispo (#162), value and gradient, for
one fixed batch under Tinker's default clip range and under a client's. Each backend is driven the
way a request drives it: its converter builds the batch, its own code picks the loss and the clip
range, and the logprobs come from the same toy model's logits."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tinkercloud.training.backends.automodel.converter import coalesce, convert_request
from tinkercloud.training.backends.automodel.losses import compute_loss
from tinkercloud.training.core.loss_registry import clip_thresholds
from tests.datums import rl_datum

V = 11
TOKENS = ([1, 4, 7, 2], [3, 5, 8])
TARGETS = ([4, 7, 2, 9], [5, 8, 6])
# sampler logprob = trainer logprob + offset, so the ratio is e^-offset: 7.4, 0.74, 0.22, 1.6 / 0.45,
# 2.7, 1; both bounds of the client range below bind, and the default upper cap (4.0) binds once
OFFSETS = ([-2.0, 0.3, 1.5, -0.5], [0.8, -1.0, 0.0])
ADVANTAGES = ([1.0, -0.5, 0.0, 2.0], [-1.5, 0.7, 1.0])
CONFIGS = [None, {"clip_low_threshold": 0.5, "clip_high_threshold": 1.5}]


def embedding():
    """The toy model: logits at a position are the row of its input token."""
    return torch.randn(V, V, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


def cispo_datums():
    lp_of = torch.log_softmax(embedding(), -1)
    return [rl_datum(tokens, targets, (lp_of[tokens, targets] + torch.tensor(offsets, dtype=torch.float64)).tolist(),
                     adv)
            for tokens, targets, offsets, adv in zip(TOKENS, TARGETS, OFFSETS, ADVANTAGES)]


def loss_and_grad(loss_of_embedding):
    E = embedding().requires_grad_(True)
    loss = loss_of_embedding(E)
    (grad,) = torch.autograd.grad(loss, E)
    return loss.detach(), grad


def automodel_cispo(loss_fn_config):
    batch = coalesce([convert_request(cispo_datums(), "cispo")], 1)
    clip = clip_thresholds("cispo", loss_fn_config)
    return loss_and_grad(lambda E: compute_loss(E[batch.input_ids], batch, clip=clip).loss)


def assert_matches_automodel(got, loss_fn_config):
    want_loss, want_grad = automodel_cispo(loss_fn_config)
    # automodel's logprobs are float32; the other two backends' are the toy model's float64
    torch.testing.assert_close(got[0], want_loss.to(got[0].dtype), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got[1], want_grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("loss_fn_config", CONFIGS)
def test_nemo_rl_cispo_is_automodels(loss_fn_config):
    """Before nemo_rl served cispo its step loss was the importance_sampling one: no clip, and the
    ratio carried the gradient."""
    pytest.importorskip("nemo_rl", reason="the loss is NeMo RL's ClippedPGLossFn")
    from tinkercloud.training.backends.nemo_rl.backend import NemoRLBackend, _step_loss_fn
    from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter
    from tinkercloud.training.backends.nemo_rl.loss_config import TINKER_PG_LOSS_DEFAULTS
    from tinkercloud.training.backends.nemo_rl.losses import TinkerSumPGLoss

    assert "cispo" in NemoRLBackend.SUPPORTED_LOSS_FNS
    handle = SimpleNamespace(loss_fn_name="cispo", config={"loss_fn": dict(TINKER_PG_LOSS_DEFAULTS)},
                             loss_fn=TinkerSumPGLoss(TINKER_PG_LOSS_DEFAULTS))
    loss_fn = _step_loss_fn(handle, loss_fn_config)
    data = NemoRLDataConverter().forward_backward_to_backend(cispo_datums(), "cispo", None)
    ids = data["input_ids"]

    def loss(E):
        next_token_logprobs = torch.log_softmax(E[ids], -1)[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
        one = torch.tensor(1.0)
        return loss_fn(next_token_logprobs, data, one, one)[0]

    assert_matches_automodel(loss_and_grad(loss), loss_fn_config)


@pytest.mark.parametrize("loss_fn_config", CONFIGS)
def test_verl_cispo_is_automodels(loss_fn_config):
    """Before verl served cispo it had no loss of that name; a cispo that read no clip range
    from the call would differ under the client's."""
    pytest.importorskip("verl", reason="the loss reads verl's padding helpers")
    from tinkercloud.training.backends.verl.backend import VerlBackend, VerlHandle, _loss_dispatch

    assert "cispo" in VerlBackend.SUPPORTED_LOSS_FNS
    engine = {"micro_batch_size_per_gpu": 1, "infer_micro_batch_size_per_gpu": 1, "ulysses_sequence_parallel_size": 1}
    handle = VerlHandle(model_id="m", backend_type="verl", config={"engine": engine}, trainer_config=None)
    td = VerlBackend()._to_tensordict(handle, cispo_datums(), "cispo",
                                      clip_range=clip_thresholds("cispo", loss_fn_config))
    ids = td["input_ids"].values()

    def loss(E):
        # what verl's FSDP engine hands the loss: each input position's logprob of the next input token
        log_probs = F.log_softmax(E[ids], -1).gather(-1, torch.roll(ids, shifts=-1)[:, None]).squeeze(-1)
        model_output = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs, td["input_ids"].offsets())}
        return _loss_dispatch(model_output=model_output, data=td, loss_name="cispo")[0]

    assert_matches_automodel(loss_and_grad(loss), loss_fn_config)
