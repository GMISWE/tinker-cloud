"""A verl optimizer step whose gradient norm is not finite. verl's engine takes no step on such a norm
and zeroes the gradients; the backend reported the step as taken and advanced the weight version. The
workers are stand-ins."""
import asyncio
import math

import pytest

pytest.importorskip("verl", reason="the backend module imports verl's types")

from tinkercloud.training.backends.base import BackendError

from . import test_sampler_sleep
from .test_sampler_sleep import ADAM, backend, events   # noqa: F401  (fixtures)


@pytest.mark.parametrize("norm", [math.inf, math.nan])
def test_a_step_with_a_non_finite_norm_fails_by_name_and_the_model_trains_on(backend, events, norm):   # noqa: F811
    """A step that returns the norm and counts as taken fails the first two asserts. One that raises
    inside the worker-call block stops the model: `failed` is set and the next step is refused."""
    handle = test_sampler_sleep._model("a", events)
    norms = iter([norm, 2.0])
    handle.worker_group.optimizer_step = lambda params, clip: {"grad_norm": next(norms)}

    async def scenario():
        with pytest.raises(BackendError, match=f"grad norm is {norm}; the optimizer step was not taken"):
            await backend.apply_optimizer_step(handle, ADAM)
        assert handle.weight_version == 0 and handle.failed is None
        result = await backend.apply_optimizer_step(handle, ADAM)
        assert result["grad_norm"] == 2.0 and handle.weight_version == 1

    asyncio.run(scenario())
