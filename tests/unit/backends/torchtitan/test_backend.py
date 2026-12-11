"""The TorchTitan scaffold is registered, serves nothing and refuses every operation (roadmap #333)."""
import asyncio
import inspect

import pytest

from tinkercloud.training.backends.base import TrainingBackend, UnsupportedFeatureError
from tinkercloud.training.backends.factory import SUPPORTED_BACKENDS, BackendFactory
from tinkercloud.training.backends.torchtitan.backend import TorchTitanBackend
from tinkercloud.training.config import BackendConfig
from tinkercloud.training.models.requests import OptimizerConfig
from tinkercloud.training.services.model_service import ModelService


def _call(backend, name):
    """Call one ABC method with a placeholder for every parameter that has no default."""
    sig = inspect.signature(getattr(backend, name))
    kwargs = {p.name: "x" for p in sig.parameters.values() if p.default is inspect.Parameter.empty}
    return asyncio.run(getattr(backend, name)(**kwargs))


def test_registered_in_the_factory_and_accepted_by_the_config():
    """Catches an entry removed from BACKEND_CLASSES: --backend torchtitan would fail at startup."""
    assert "torchtitan" in SUPPORTED_BACKENDS
    assert BackendFactory.backend_class("torchtitan") is TorchTitanBackend
    assert BackendConfig(backend_type="torchtitan").backend_type == "torchtitan"


def test_serves_no_loss_and_no_optimizer_yet():
    """Catches a declaration added before its implementation: a loss or family named here is
    accepted by the services and then reaches a method that cannot compute it."""
    assert TorchTitanBackend.SUPPORTED_LOSS_FNS == frozenset()
    assert TorchTitanBackend.SUPPORTED_OPTIMIZERS == frozenset()


@pytest.mark.parametrize("name", sorted(TrainingBackend.__abstractmethods__))
def test_every_operation_refuses_naming_the_backend_and_the_roadmap(name):
    """Catches an operation that returns a value or a handle: a caller that skips the services
    would take it for a result of a backend that has no implementation."""
    with pytest.raises(UnsupportedFeatureError, match=rf"{name}.*torchtitan.*tinker-cloud#333"):
        _call(TorchTitanBackend(), name)


def test_the_service_refuses_a_request_before_it_reaches_the_backend():
    """Catches a scaffold that accepts requests at the service layer: the 400 for the
    optimizer family comes from the backend's own declaration."""
    service = ModelService(backend=TorchTitanBackend(), store=None, sample_futures=None)
    with pytest.raises(ValueError, match="adamw.*TorchTitanBackend|TorchTitanBackend.*adamw"):
        service.require_optimizer(OptimizerConfig(type="adamw"))
