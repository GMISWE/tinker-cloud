"""CheckpointService with an on-disk store: interrupted saves, export results, listing and latest checkpoints."""
import asyncio
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tinkercloud.training.backends.fake.backend import FakeBackend
from tinkercloud.training.checkpoints import CheckpointKind, CheckpointRef, CheckpointSaveOptions, CheckpointStore
from tinkercloud.training.checkpoints.store import CheckpointNotFound
from tinkercloud.training.checkpoints import store as store_module
from tinkercloud.training.services.checkpoint_service import CheckpointService
from tinkercloud.training.storage.metadata import MetadataStorage

ADAMW = {"type": "adamw"}
SAVE_OPTIONS = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)
W, S, E = CheckpointKind.WEIGHTS, CheckpointKind.SAMPLER_WEIGHTS, CheckpointKind.EXTERNAL_WEIGHTS


@pytest.fixture
def store(tmp_path):
    return CheckpointStore(tmp_path / "ckpt", MetadataStorage(tmp_path / "meta"))


@pytest.fixture
def service(store):
    return CheckpointService(backend=None, store=store)


def _save(store, model_id, kind, name, created_at, payload=b"", complete=True, persist=True):
    t = store.begin_save(model_id, kind, name, options=SAVE_OPTIONS, persist=persist, optimizer_config=ADAMW)
    if persist and payload:
        (t.root / "w.bin").write_bytes(payload)
    if complete:
        store.complete(t.ref)
    rec = store.get(t.ref)
    rec["created_at"] = created_at   # deterministic order; the store keeps created_at across writes
    store._write(t.ref, rec)
    return t.ref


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
            service = CheckpointService(backend, store)
            clients = {"m": {"backend_handle": handle, "optimizer_config": ADAMW}}
            result = await service.save_weights_external(
                "m", "save", "hf", CheckpointSaveOptions(ttl_seconds=3600, overwrite=True, user_metadata=None), clients,
            )
            ref = CheckpointRef.make("m", E, "hf")
            exported = store.root(ref)
            assert result["path"] == ref.uri
            assert result["size_bytes"] == sum((exported / name).stat().st_size
                                               for name in ("adapter_config.json", "adapter_model.safetensors"))
            with pytest.raises(CheckpointNotFound, match="Checkpoint expired"):
                store.files(ref)
            assert store.sweep_expired() == 1
        finally:
            await backend.close()

    asyncio.run(main())


@pytest.fixture(params=[(W, CheckpointService.save_weights), (S, CheckpointService.save_weights_for_sampler),
                        (E, CheckpointService.save_weights_external)], ids=["weights", "sampler", "external"])
def resave(request, store):
    """An existing checkpoint, the backend write, and a call that overwrites the same name."""
    kind, save = request.param
    ref = _save(store, "m", kind, "latest", "2026-01-01T00:00:01", b"old")
    write = AsyncMock()
    service = CheckpointService(SimpleNamespace(save_checkpoint=write, export_external_weights=write), store)
    clients = {"m": {"backend_handle": SimpleNamespace(weight_version=2), "optimizer_config": ADAMW}}
    return ref, write, partial(save, service, "m", "request", "latest", SAVE_OPTIONS, clients)


def test_a_failed_completion_write_rolls_back_and_allows_a_retry(store, resave, monkeypatch):
    """The backend returned but the completed record could not be committed. The name used to stay pending."""
    ref, _, save = resave
    write = store._write

    def fail_completion(key, rec):
        if rec["status"] == "completed" and rec["step"] == 2:
            raise OSError("completion failed")
        write(key, rec)

    monkeypatch.setattr(store, "_write", fail_completion)
    with pytest.raises(OSError, match="completion failed"):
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


def test_an_unwritable_rollback_keeps_the_backend_error_and_does_not_block_delete(store, resave, monkeypatch):
    """A second failure while writing the old record must not turn a dead save into a live one."""
    ref, write, save = resave
    write.side_effect = RuntimeError("backend failed")
    original = store._write

    def fail_rollback(key, rec):
        if rec["status"] == "completed":
            raise OSError("rollback failed")
        original(key, rec)

    with monkeypatch.context() as m:
        m.setattr(store, "_write", fail_rollback)
        with pytest.raises(RuntimeError, match="backend failed"):
            asyncio.run(save())
    assert store.delete(ref) and not store.root(ref).exists()


class TestListAll:
    def test_pages_every_run_newest_first_with_a_total(self, store, service):
        _save(store, "run_a", W, "a1", "2026-01-01T00:00:01", b"x")
        _save(store, "run_b", W, "b1", "2026-01-01T00:00:03", b"xyz")
        _save(store, "run_a", S, "a1", "2026-01-01T00:00:02", b"xy")
        _save(store, "run_b", S, "eph", "2026-01-01T00:00:04", persist=False)   # ephemeral: never listed

        page, total = service.list_all_checkpoints(limit=2, offset=0)
        assert total == 3
        assert [c.tinker_path for c in page] == ["tinker://run_b/weights/b1", "tinker://run_a/sampler_weights/a1"]
        assert [c.size_bytes for c in page] == [3, 2]
        assert page[1].checkpoint_id == "sampler_weights/a1" and page[1].checkpoint_type == "sampler"

        rest, total = service.list_all_checkpoints(limit=2, offset=2)
        assert total == 3 and [c.tinker_path for c in rest] == ["tinker://run_a/weights/a1"]
        assert service.list_all_checkpoints(limit=5, offset=9) == ([], 3)

    def test_sizes_are_walked_for_the_page_only(self, store, service, monkeypatch):
        for i in range(5):
            _save(store, "run", W, f"c{i}", f"2026-01-01T00:00:0{i}", b"x")
        walked = []
        size_bytes = store.size_bytes
        monkeypatch.setattr(store, "size_bytes", lambda ref: walked.append(ref.name) or size_bytes(ref))
        page, total = service.list_all_checkpoints(limit=2, offset=1)
        assert total == 5 and walked == ["c3", "c2"] and [c.size_bytes for c in page] == [1, 1]

    def test_expired_checkpoints_are_absent_from_run_listings_pages_and_totals(self, store, service):
        a = _save(store, "run_a", W, "a1", "2026-01-01T00:00:01")
        b = _save(store, "run_b", S, "b1", "2026-01-01T00:00:02")
        expired = _save(store, "run_a", W, "expired", "2026-01-01T00:00:03")
        assert store.set_ttl(expired, 0)
        assert [c.tinker_path for c in service.list_checkpoints("run_a")] == [a.uri]
        page, total = service.list_all_checkpoints(limit=1, offset=0)
        assert total == 2 and [c.tinker_path for c in page] == [b.uri]
        page, total = service.list_all_checkpoints(limit=1, offset=1)
        assert total == 2 and [c.tinker_path for c in page] == [a.uri]
        assert service.list_all_checkpoints(limit=1, offset=2) == ([], 2)
        assert store.get(expired) is not None


class TestLatest:
    def test_newest_loadable_of_each_kind(self, store, service):
        _save(store, "run", W, "w1", "2026-01-01T00:00:01")
        _save(store, "run", W, "w2", "2026-01-01T00:00:03")
        _save(store, "run", W, "w3", "2026-01-01T00:00:05", complete=False)   # pending: not loadable
        _save(store, "run", S, "s1", "2026-01-01T00:00:02")
        _save(store, "run", E, "hf", "2026-01-01T00:00:09")                   # not a kind TrainingRun names
        latest = service.latest_checkpoints("run")
        assert latest["last_checkpoint"].tinker_path == "tinker://run/weights/w2"
        assert latest["last_checkpoint"].checkpoint_type == "training"
        assert latest["last_sampler_checkpoint"].tinker_path == "tinker://run/sampler_weights/s1"

    def test_failed_and_expired_are_skipped(self, store, service):
        ok = _save(store, "run", W, "ok", "2026-01-01T00:00:01")
        bad = _save(store, "run", W, "bad", "2026-01-01T00:00:02", complete=False)
        store.fail(bad, "boom")
        old = _save(store, "run", W, "old", "2026-01-01T00:00:03")
        rec = store.get(old)
        rec["expires_at"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        store._write(old, rec)
        assert service.latest_checkpoints("run")["last_checkpoint"].tinker_path == ok.uri

    def test_latest_skips_training_checkpoint_that_expires_during_sampler_size_walk(self, store, service, monkeypatch):
        fallback = _save(store, "run", W, "w1", "2026-01-01T00:00:01")
        training = _save(store, "run", W, "w2", "2026-01-01T00:00:02")
        sampler = _save(store, "run", S, "s1", "2026-01-01T00:00:03", b"x")

        class Clock(datetime):
            current = datetime(2026, 1, 1, tzinfo=timezone.utc)

            @classmethod
            def now(cls, tz=None):
                return cls.current

        monkeypatch.setattr(store_module, "datetime", Clock)
        assert store.set_ttl(training, 1)

        measure = store.size_bytes

        def size_bytes(ref):
            size = measure(ref)
            if ref == sampler:
                Clock.current += timedelta(seconds=1)
            return size

        monkeypatch.setattr(store, "size_bytes", size_bytes)
        latest = service.latest_checkpoints("run")
        assert latest["last_checkpoint"].tinker_path == fallback.uri
        assert latest["last_sampler_checkpoint"].tinker_path == sampler.uri
