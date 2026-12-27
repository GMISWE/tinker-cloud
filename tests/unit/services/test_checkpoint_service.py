"""CheckpointService with a real store: interrupted saves and export results."""
import asyncio
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tinkercloud_state_client import StateRefused, StateUnavailable

from tinkercloud.training.backends.fake.backend import FakeBackend
from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import CheckpointRef, CheckpointSaveOptions
from tinkercloud.training.checkpoints.store import CheckpointNotFound
from tinkercloud.training.checkpoints import store as store_module
from tinkercloud.training.services.checkpoint_service import CheckpointService

ADAMW = {"type": "adamw"}
SAVE_OPTIONS = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)
W, S, E = CheckpointKind.WEIGHTS, CheckpointKind.SAMPLER_WEIGHTS, CheckpointKind.EXTERNAL_WEIGHTS


def test_external_save_reports_bytes_even_if_ttl_elapses_during_export(store, monkeypatch):
    """The write succeeded. Its result does not read the checkpoint back through expiry-gated downloads."""
    class Clock(datetime):
        current = datetime(2026, 1, 1, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current

    class SlowExport(FakeBackend):
        async def export_external_weights(self, handle, root, step):
            await super().export_external_weights(handle, root, step)
            Clock.current += timedelta(hours=1)

    monkeypatch.setattr(store_module, "datetime", Clock)

    async def main():
        backend = SlowExport()
        handle = await backend.create_model("m", "create", "fake/tiny", 0, lora_config={"rank": 1}, optimizer="adamw")
        try:
            service = CheckpointService(backend, store.real)
            clients = {"m": {"backend_handle": handle, "optimizer_config": ADAMW}}
            result = await service.save_weights_external(
                "m", "save", "hf", CheckpointSaveOptions(ttl_seconds=3600, overwrite=True, user_metadata=None), clients,
            )
            ref = CheckpointRef.make("m", E, "hf")
            exported = store.root(await store.real.get(ref))
            assert result["path"] == ref.uri
            assert result["size_bytes"] == sum((exported / name).stat().st_size
                                               for name in ("adapter_config.json", "adapter_model.safetensors"))
            with pytest.raises(CheckpointNotFound, match="Checkpoint expired"):
                await store.real.files(ref)
            assert await store.real.sweep_expired() == 1
        finally:
            await backend.close()

    asyncio.run(main())


@pytest.fixture(params=[(W, CheckpointService.save_weights), (S, CheckpointService.save_weights_for_sampler),
                        (E, CheckpointService.save_weights_external)], ids=["weights", "sampler", "external"])
def resave(request, store):
    """An existing checkpoint, the backend write, and a call that overwrites the same name."""
    kind, save = request.param
    old = store.begin_save("m", kind, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
    (old.root / "w.bin").write_bytes(b"old")
    store.complete(old)
    write = AsyncMock()
    service = CheckpointService(SimpleNamespace(save_checkpoint=write, export_external_weights=write), store.real)
    clients = {"m": {"backend_handle": SimpleNamespace(weight_version=2), "optimizer_config": ADAMW}}
    return old.ref, write, partial(save, service, "m", "request", "latest", SAVE_OPTIONS, clients)


def test_a_completion_the_state_server_refuses_leaves_the_old_checkpoint_and_allows_a_retry(store, resave, monkeypatch):
    """The backend returned but the completed record could not be written. The name used to stay pending."""
    ref, _, save = resave

    async def refused(ticket):
        raise StateRefused("OOM")
    with monkeypatch.context() as m:
        m.setattr(store.real, "complete", refused)
        with pytest.raises(StateRefused):
            asyncio.run(save())
    assert (store.require(ref) / "w.bin").read_bytes() == b"old"
    asyncio.run(save())
    assert store.get(ref)["step"] == 3


def test_a_cancelled_save_restores_the_checkpoint_and_propagates_cancellation(store, resave):
    """CancelledError bypasses an except Exception around the backend call."""
    ref, write, save = resave

    async def cancel_in_flight():
        started = asyncio.Event()

        async def blocked(handle, root, step, persist=True):
            (root / "w.bin").write_bytes(b"partial")
            started.set()
            await asyncio.Future()

        write.side_effect = blocked
        task = asyncio.create_task(save())
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_in_flight())
    assert (store.require(ref) / "w.bin").read_bytes() == b"old"
    assert store.get(ref)["step"] == 1


def test_an_unwritable_rollback_keeps_the_backend_error_and_is_made_up_for(store, resave, monkeypatch):
    """A second failure while taking the save back must not replace the first, nor turn a dead save into a live one."""
    ref, write, save = resave
    write.side_effect = RuntimeError("backend failed")

    async def unanswered(ticket, error):
        raise StateUnavailable("no answer")
    with monkeypatch.context() as m:
        m.setattr(store.real, "fail", unanswered)
        with pytest.raises(RuntimeError, match="backend failed"):
            asyncio.run(save())
    store.record_failures()
    assert (store.require(ref) / "w.bin").read_bytes() == b"old" and store.delete(ref)


def test_a_load_the_state_server_does_not_record_is_done(store, monkeypatch):
    """The model held the weights, and the client was told that the load failed."""
    saved = store.begin_save("m", W, "w", options=SAVE_OPTIONS, optimizer_config=ADAMW)
    store.complete(saved)
    backend = SimpleNamespace(load_checkpoint=AsyncMock())
    monkeypatch.setattr(store.real.record_store, "update_run", AsyncMock(side_effect=StateRefused("OOM")))
    done = asyncio.run(CheckpointService(backend, store.real).load_weights(
        "n", "r", saved.ref, {"n": {"backend_handle": object()}}))
    assert done["path"] == saved.ref.uri and backend.load_checkpoint.await_count == 1


@pytest.mark.parametrize("fails", [False, True], ids=["ends", "fails"])
def test_a_load_reads_its_checkpoint_though_it_is_deleted_meanwhile(store, fails):
    """The load waited behind other models' work on the backend, and the sweep removed its files. On automodel the
    ranks' FileNotFoundError then ended the training group, and with it every model that shared it."""
    saved = store.begin_save("m", W, "w", options=SAVE_OPTIONS, optimizer_config=ADAMW)
    (saved.root / "w.bin").write_bytes(b"weights")
    store.complete(saved)
    read = []

    async def load_checkpoint(handle, root, optimizer):
        assert await store.real.delete(saved.ref)
        await store.real.remove_dropped(older_than_s=-1)
        read.append((root / "w.bin").read_bytes())
        if fails:
            raise RuntimeError("does not fit this model")

    load = CheckpointService(SimpleNamespace(load_checkpoint=load_checkpoint), store.real).load_weights(
        "n", "r", saved.ref, {"n": {"backend_handle": object()}})
    if fails:
        with pytest.raises(RuntimeError, match="does not fit"):
            asyncio.run(load)
    else:
        asyncio.run(load)
    assert read == [b"weights"]
    assert store.remove_dropped(older_than_s=-1) == 1 and not saved.root.exists()


def test_a_loaded_run_records_utc_on_a_non_utc_host(store, utc_run_clock):
    """Catches load stamping local time, independently of create and delete."""
    store.save_run("n", {"last_request_time": "2000-01-01T00:00:00"})
    saved = store.begin_save("m", W, "w", options=SAVE_OPTIONS, optimizer_config=ADAMW)
    store.complete(saved)
    backend = SimpleNamespace(load_checkpoint=AsyncMock())
    asyncio.run(CheckpointService(backend, store.real).load_weights(
        "n", "r", saved.ref, {"n": {"backend_handle": object()}}))
    assert asyncio.run(store.record_store.run("n"))["last_request_time"] == utc_run_clock
