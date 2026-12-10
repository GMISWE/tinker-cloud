"""A DTensor optimizer step whose gradient norm is not finite: the worker took no step, so the backend
refuses the step by name before it advances the weight version, wakes the engine and trains on."""
import math

import pytest

from tinkercloud.training.backends.base import BackendError, ModelFailed

from .step_stand_ins import make_rig, run, step


@pytest.mark.parametrize("norm", [math.inf, -math.inf, math.nan])
def test_a_step_with_a_non_finite_norm_is_refused_and_the_model_trains_on(monkeypatch, norm):
    """Regressions guarded: the refusal came only when the result was checked, after the version
    advanced and the engine was refit with weights that had not moved (the version then names weights
    that do not exist); and a refusal that left the colocated engine asleep, where the next sample
    never returned (none in 300 s on a live server)."""
    async def body(backend, handle, log):
        handle.policy.outcomes = [norm, 1.5]
        with pytest.raises(BackendError) as refused:
            await step(backend, handle)
        assert not isinstance(refused.value, ModelFailed) and handle.failure is None
        assert f"grad norm is {norm}" in str(refused.value) and "not taken" in str(refused.value)
        assert handle.weight_version == 0 and handle.generation_synced_version == 0
        assert "refit" not in log
        # the step put the engine to sleep; it wakes after the training pass, with the weights it holds
        assert [call for call in log if call.startswith("engine.")] == ["engine.sleep", "engine.wake"]
        assert log.index("policy.train") < log.index("engine.wake")
        assert handle.generation_state == "generation_ready"
        assert handle.training_resident is False   # the wake offloaded the policy: the next step prepares it

        result = await step(backend, handle)
        assert result["grad_norm"] == 1.5
        assert handle.weight_version == 1
        assert log.count("refit") == 1
        assert log.count("policy.prepare_for_training") == 2

    run(make_rig(monkeypatch, megatron=False), body)
