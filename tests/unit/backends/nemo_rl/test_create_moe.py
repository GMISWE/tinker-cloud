"""A mixture-of-experts model whose train steps the Automodel worker would refuse is refused at create."""
from types import SimpleNamespace

import pytest

pytest.importorskip("nemo_rl")
import nemo_rl.algorithms.utils as nemo_utils
import nemo_rl.models.policy.lm_policy as lm_policy
import ray

from tinkercloud.training.backends.nemo_rl import backend as nb


@pytest.fixture
def calls(monkeypatch):
    """What the create calls on the policy's workers, whose mixture-of-experts check refuses."""
    calls = []

    def run_all_workers_single_data(method):
        calls.append(method)
        raise ValueError("requires MoE auxiliary loss coefficient=0")

    policy = SimpleNamespace(
        worker_group=SimpleNamespace(run_all_workers_single_data=run_all_workers_single_data),
        sharding_annotations=SimpleNamespace(get_axis_size=lambda _: 1))
    monkeypatch.setattr(lm_policy, "Policy", lambda **_: policy)
    monkeypatch.setattr(nemo_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    return calls


def build(automodel):
    return nb._build_components(
        {"policy": {"model_name": "fake/moe", "automodel_cfg": {"enabled": automodel}}, "loss_fn": {}},
        checkpoint_path=None, debug_train_only=True, colocated_inference=True, refit_memory_ratio=0.3,
        cluster=None, inference_cluster=None)


def test_a_model_the_automodel_worker_cannot_train_is_refused_at_create(calls):
    """Regression guarded: the create succeeded and every forward_backward after it failed."""
    with pytest.raises(ValueError, match="MoE auxiliary loss"):
        build(automodel=True)
    assert calls == ["validate_sc_moe_gates"]


def test_a_megatron_model_skips_the_check(calls):
    """Regression guarded: the Megatron worker has no such method, so an unconditional check fails its create."""
    build(automodel=False)
    assert calls == []
