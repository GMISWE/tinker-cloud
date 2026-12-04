import hmac
import subprocess

import pytest


@pytest.fixture
def no_gpu_source(monkeypatch):
    """A machine detect_num_gpus() has nothing to read on: no env var, no Ray cluster, no nvidia-smi."""
    monkeypatch.delenv("NUM_GPUS", raising=False)
    monkeypatch.delenv("SLIME_NUM_GPUS", raising=False)
    import ray
    monkeypatch.setattr(ray, "is_initialized", lambda: False)

    def no_binary(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(subprocess, "run", no_binary)


@pytest.fixture
def compared_keys(monkeypatch):
    """The second argument of every hmac.compare_digest call, in call order; the real comparison still runs."""
    compared = []
    real = hmac.compare_digest
    monkeypatch.setattr(hmac, "compare_digest", lambda a, b: compared.append(b) or real(a, b))
    return compared
