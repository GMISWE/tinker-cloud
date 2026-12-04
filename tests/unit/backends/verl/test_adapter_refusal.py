"""verl refuses an interchange (PEFT) adapter at load_checkpoint and says it cannot load one.

Catches: a refusal that tells the client to pass the adapter at create_model, which no request field can do;
the client would follow it and fail again. The message reaches the client once, not wrapped in a second
BackendError that repeats it."""
import asyncio
from pathlib import Path

import pytest

pytest.importorskip("verl", reason="the backend module imports verl's types")

from tinkercloud.training.backends.base import BackendError
from tinkercloud.training.checkpoints.interchange import ADAPTER_WEIGHTS_FILE, hf_adapter_dir

from . import test_pass_lock, test_sampler_sleep
from .test_scheduler_order import _checkpoint_model

events = test_sampler_sleep.events
sleep_backend = test_sampler_sleep.backend
backend = test_pass_lock.backend


def test_an_interchange_adapter_is_refused_as_one_verl_cannot_load(backend, events, tmp_path):
    adapter = Path(hf_adapter_dir(str(tmp_path)))
    adapter.mkdir(parents=True)
    (adapter / ADAPTER_WEIGHTS_FILE).write_bytes(b"")
    handle = _checkpoint_model("a", events)

    with pytest.raises(BackendError) as caught:
        asyncio.run(backend.load_checkpoint(handle, tmp_path))

    assert str(caught.value) == ("[verl] load_checkpoint: verl cannot load an interchange (PEFT) adapter; "
                                 "it loads only checkpoints that verl saved")
    assert ("load", "a") not in events
