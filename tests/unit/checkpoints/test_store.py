"""The checkpoint store: identity <-> directory, the per-model counter, the
pending/completed/failed record and what a reader is allowed to see.

Pure filesystem tests; no backend, no server."""
import json
import shutil

import pytest

from tinkercloud.training.checkpoints import (
    CheckpointDeleteFailed,
    CheckpointExists,
    CheckpointFailed,
    CheckpointKind,
    CheckpointKindMismatch,
    CheckpointNotFound,
    CheckpointPending,
    CheckpointRef,
    CheckpointSaveOptions,
    CheckpointStore,
    InvalidCheckpointPath,
)
from tinkercloud.training.storage.metadata import MetadataReadError, MetadataStorage

ADAMW = {"type": "adamw"}   # the family record every save carries
SAVE_OPTIONS = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)
NO_OVERWRITE = CheckpointSaveOptions(ttl_seconds=None, overwrite=False, user_metadata=None)
TTL_OPTIONS = CheckpointSaveOptions(ttl_seconds=0, overwrite=True, user_metadata=None)

W, S = CheckpointKind.WEIGHTS, CheckpointKind.SAMPLER_WEIGHTS


def _rmtree_stuck_on(name):
    """A shutil.rmtree that cannot remove the tree called `name`, behaving as the real one does: it raises,
    or with ignore_errors=True it quietly leaves the files. Other trees go through the real function."""
    real = shutil.rmtree

    def rmtree(path, ignore_errors=False, **kwargs):
        if path.name != name:
            return real(path, ignore_errors=ignore_errors, **kwargs)
        if ignore_errors:
            return
        raise PermissionError(13, "Permission denied", str(path))
    return rmtree


def _raises(exc):
    def fail(*_args, **_kwargs):
        raise exc
    return fail


class TestRef:
    def test_round_trip(self):
        ref = CheckpointRef.parse("tinker://model_a/weights/step-3")
        assert (ref.model_id, ref.kind, ref.name) == ("model_a", W, "step-3")
        assert ref.uri == "tinker://model_a/weights/step-3"
        assert CheckpointRef.parse("tinker://m/sampler_weights/final").kind is S

    @pytest.mark.parametrize("bad", [
        "/data/checkpoints/m/x", "tinker://m", "tinker://m/x", "tinker://m/weights",
        "tinker://m/weights/a/b", "tinker://m/native/x", "tinker://m/weights/..", "tinker:///weights/x",
        "", None,
    ])
    def test_everything_else_is_refused(self, bad):
        with pytest.raises(InvalidCheckpointPath):
            CheckpointRef.parse(bad)

    def test_make_validates_segments(self):
        with pytest.raises(InvalidCheckpointPath):
            CheckpointRef.make("m", W, "a/b")

    @pytest.mark.parametrize("kind, limit", [
        (W, 241), (S, 233), (CheckpointKind.EXTERNAL_WEIGHTS, 232),
    ])
    @pytest.mark.parametrize("prefix", ["", "é" * 100])
    def test_make_refuses_names_that_exceed_255_bytes(self, store, kind, limit, prefix):
        """The record filename includes both the kind prefix and the .json suffix."""
        # Name alone is too long.
        with pytest.raises(InvalidCheckpointPath, match="exceeds 255 UTF-8 bytes"):
            CheckpointRef.make("m", kind, "x" * 256)
        name = prefix + "x" * (limit - len(prefix.encode("utf-8")))
        t = store.begin_save("m", kind, name, options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(t.ref)
        with pytest.raises(InvalidCheckpointPath, match="record filename"):
            store.begin_save("m", kind, name + "x", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert store.require(t.ref) == t.root
        assert list(t.root.parent.iterdir()) == [t.root]

    def test_long_name_does_not_remove_existing_checkpoint(self, store):
        # The bug: begin_save removed the old directory before the write failed.
        ok = CheckpointRef.make("m", W, "ok-name")
        store.begin_save("m", W, "ok-name", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(ok)
        assert store.require(ok).is_dir()
        with pytest.raises(InvalidCheckpointPath):
            store.begin_save("m", W, "x" * 256, options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert store.require(ok).is_dir()  # old checkpoint still there

    @pytest.mark.parametrize("name, message", [("x" * 256, "exceeds 255 UTF-8 bytes"), ("x" * 242, "record filename")])
    def test_parse_refuses_names_that_make_refuses(self, store, name, message):
        """A read names a checkpoint by URI; a name no save could have taken is malformed (400), not a
        filesystem error (500) when the store looks for its record."""
        with pytest.raises(InvalidCheckpointPath, match=message):
            store.require(CheckpointRef.parse(f"tinker://m/weights/{name}"))

    def test_make_refuses_name_measured_in_bytes_not_characters(self):
        # 130 two-byte characters == 260 bytes, refused because the name alone is too long.
        with pytest.raises(InvalidCheckpointPath, match="exceeds 255 UTF-8 bytes"):
            CheckpointRef.make("m", W, "é" * 130)
        # 120 two-byte characters == 240 bytes; one more exceeds the record filename limit.
        CheckpointRef.make("m", W, "é" * 120)
        with pytest.raises(InvalidCheckpointPath, match="record filename"):
            CheckpointRef.make("m", W, "é" * 121)


class TestLayout:
    def test_roots_by_kind_and_native_area(self, store):
        assert store.root(CheckpointRef.make("m", W, "c1")) == store.base / "m" / "weights" / "c1"
        assert store.root(CheckpointRef.make("m", S, "c1")) == store.base / "m" / "sampler_weights" / "c1"
        native = store.native_root("m")
        assert native == store.base / "m" / "native" and native.is_dir()


class TestSaveLifecycle:
    def test_begin_creates_an_empty_root_and_a_pending_record(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, weight_version=4, optimizer_config=ADAMW)
        assert t.root.is_dir() and not any(t.root.iterdir()) and t.step == 1
        rec = store.get(t.ref)
        assert rec["status"] == "pending" and rec["weight_version"] == 4 and rec["ephemeral"] is False
        with pytest.raises(CheckpointPending):
            store.require(t.ref)
        store.complete(t.ref)
        assert store.require(t.ref) == t.root
        assert store.get(t.ref)["completed_at"]

    def test_failed_save_is_visible_as_failed(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(t.ref, "disk full")
        with pytest.raises(CheckpointFailed, match="disk full"):
            store.require(t.ref)

    def test_counter_is_monotonic_across_failures_deletes_and_overwrites(self, store):
        a = store.begin_save("m", W, "a", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(a.ref)
        b = store.begin_save("m", W, "b", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.fail(b.ref, "x")
        assert (a.step, b.step) == (1, 2)
        store.delete(a.ref)
        c = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(c.ref)
        assert c.step == 3                      # deleted a's 1 and failed b's 2 are never reused
        again = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW)   # same name saved twice: new counter, old bytes gone
        assert again.step == 4 and again.root == c.root and not any(again.root.iterdir())
        s = store.begin_save("m", S, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(s.ref)
        assert s.step == 5                      # one counter per model, both kinds
        assert store.next_step("other") == 1    # per model

    def test_counter_is_not_reused_after_the_newest_save_is_deleted(self, store):
        a = store.begin_save("m", W, "a", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(a.ref)
        b = store.begin_save("m", W, "b", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(b.ref)
        assert store.delete(b.ref)
        c = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert c.step == 3                      # b's 2 named b's native artifact; a later save must not take it

    def test_counter_is_not_reused_after_every_checkpoint_expired(self, store):
        x = store.begin_save("m", W, "x", options=TTL_OPTIONS, optimizer_config=ADAMW); store.complete(x.ref)
        assert store.sweep_expired() == 1       # the model now has no record at all
        y = store.begin_save("m", W, "y", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert y.step == 2
        assert store.records("m") == [store.get(y.ref)]   # the counter is not listed as a checkpoint

    def test_a_corrupt_counter_is_an_error_not_a_reused_step(self, store):
        a = store.begin_save("m", W, "a", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(a.ref)
        b = store.begin_save("m", W, "b", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(b.ref)
        assert store.delete(b.ref)
        (store.metadata.checkpoints_dir / "m" / "counter.json").write_text("{")
        with pytest.raises(MetadataReadError):   # skipping it would hand out b's 2 again
            store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW)

    def test_begin_replaces_stale_bytes_under_the_same_name(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "old").write_text("x")
        store.complete(t.ref)
        t2 = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert not (t2.root / "old").exists()

    def test_begin_refuses_an_existing_name_without_overwrite(self, store):
        options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata={"run": "first"})
        t = store.begin_save("m", W, "c1", options=options, optimizer_config=ADAMW)
        (t.root / "weights").write_text("old")
        store.complete(t.ref)
        with pytest.raises(CheckpointExists, match="already exists"):
            store.begin_save("m", W, "c1", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert (t.root / "weights").read_text() == "old"
        assert store.get(t.ref)["user_metadata"] == {"run": "first"}

        pending = store.begin_save("m", W, "c2", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        with pytest.raises(CheckpointExists, match="already exists"):
            store.begin_save("m", W, "c2", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert store.get(pending.ref)["status"] == "pending"

    def test_begin_reuses_failed_and_expired_names_without_overwrite(self, store):
        failed = store.begin_save("m", W, "failed", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(failed.ref, "disk full")
        retry = store.begin_save("m", W, "failed", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert store.get(retry.ref)["status"] == "pending"

        expired = store.begin_save("m", W, "expired", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(expired.ref)
        assert store.set_ttl(expired.ref, 0)
        retry = store.begin_save("m", W, "expired", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert store.get(retry.ref)["status"] == "pending"

    def test_ephemeral_save_has_no_step_no_root_and_is_not_listed(self, store):
        t = store.begin_save("m", S, "m_1_abcd", options=SAVE_OPTIONS, persist=False, weight_version=2, optimizer_config=ADAMW)
        assert t.step is None and not t.root.exists()
        store.complete(t.ref)
        assert store.get(t.ref)["ephemeral"] is True
        assert store.list("m") == []
        assert store.next_step("m") == 1        # consumed nothing


class TestReads:
    def test_require_checks_kind(self, store):
        t = store.begin_save("m", S, "s1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(t.ref)
        with pytest.raises(CheckpointKindMismatch):
            store.require(t.ref, kind=W)
        with pytest.raises(CheckpointKindMismatch):
            store.resolve_resume(t.ref, optimizer=True)   # a sampler checkpoint loads weights only
        assert store.require(t.ref, kind=S) == t.root

    def test_unknown_is_not_found(self, store):
        with pytest.raises(CheckpointNotFound):
            store.require(CheckpointRef.make("m", W, "nope"))
        assert store.delete(CheckpointRef.make("m", W, "nope")) is False

    def test_list_reports_uri_status_and_size(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_bytes(b"12345")
        store.complete(t.ref)
        p = store.begin_save("m", W, "c2", options=SAVE_OPTIONS, optimizer_config=ADAMW)      # still pending: listed, marked
        [c2, c1] = store.list("m")
        assert c1["uri"] == t.ref.uri and c1["size_bytes"] == 5 and c1["status"] == "completed"
        assert c2["uri"] == p.ref.uri and c2["status"] == "pending"

    def test_expired_checkpoint_is_hidden_but_counted_until_swept(self, store):
        t = store.begin_save("m", W, "expired", options=TTL_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_bytes(b"12345")
        store.complete(t.ref)
        with pytest.raises(CheckpointNotFound, match="expired"):
            store.require(t.ref)
        assert store.list("m") == []
        assert store.get(t.ref) is not None and t.root.is_dir()
        assert store.usage() == (1, 5)
        assert store.sweep_expired() == 1
        assert store.get(t.ref) is None and not t.root.exists()
        assert store.usage() == (0, 0)

    def test_pending_and_failed_checkpoints_remain_listed_past_their_ttl(self, store):
        p = store.begin_save("m", W, "pending", options=TTL_OPTIONS, optimizer_config=ADAMW)
        f = store.begin_save("m", W, "failed", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.fail(f.ref, "disk full")
        assert {(c["uri"], c["status"]) for c in store.list("m")} == {
            (p.ref.uri, "pending"), (f.ref.uri, "failed"),
        }


class TestDeletion:
    def test_delete_removes_record_and_bytes_but_not_native(self, store):
        native = store.native_root("m")
        (native / "iter_0000001").mkdir()
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("x")
        store.complete(t.ref)
        assert store.delete(t.ref) is True
        assert not t.root.exists() and store.get(t.ref) is None
        assert (native / "iter_0000001").is_dir()

    def test_a_delete_that_cannot_remove_the_bytes_keeps_the_record_and_says_why(self, store, monkeypatch):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("x")
        store.complete(t.ref)
        completed_at = store.get(t.ref)["completed_at"]
        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("c1"))
        with pytest.raises(CheckpointDeleteFailed, match="Could not delete checkpoint .*Permission denied") as caught:
            store.delete(t.ref)   # a CheckpointError, so the client is told why instead of a bare 500
        assert caught.value.status_code == 500 and isinstance(caught.value.__cause__, PermissionError)
        rec = store.get(t.ref)   # the record is kept, so the checkpoint is still listed while its bytes remain
        assert rec["status"] == "failed" and "delete did not finish" in rec["error"]
        assert rec["completed_at"] == completed_at   # when the save finished is still true
        assert (t.root / "blob").is_file()
        with pytest.raises(CheckpointFailed, match="partly deleted"):   # not "creation failed": the save worked
            store.require(t.ref)
        monkeypatch.undo()
        assert store.delete(t.ref) is True   # a retry removes the bytes and then the record
        assert not t.root.exists() and store.get(t.ref) is None

    def test_a_checkpoint_still_being_saved_is_not_deleted(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("half")
        with pytest.raises(CheckpointPending, match="cannot be deleted yet"):
            store.delete(t.ref)
        assert (t.root / "blob").is_file() and store.get(t.ref)["status"] == "pending"
        store.complete(t.ref)   # the backend finishing afterwards finds the record it expects
        assert store.require(t.ref) == t.root
        assert store.delete(t.ref) is True

    def test_the_expiry_sweep_survives_a_checkpoint_it_cannot_delete(self, store, monkeypatch):
        stuck = store.begin_save("m", W, "stuck", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.complete(stuck.ref)
        fine = store.begin_save("m", W, "fine", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.complete(fine.ref)
        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("stuck"))
        assert store.sweep_expired() == 1   # "fine" went; "stuck" is logged and left for the next sweep
        assert store.get(fine.ref) is None and store.get(stuck.ref) is not None
        monkeypatch.undo()
        assert store.sweep_expired() == 1 and store.get(stuck.ref) is None

    def test_a_failing_metadata_volume_is_reported_as_a_failed_delete_not_a_raw_oserror(self, store, monkeypatch):
        """The volume that holds the records can be the thing that fails (read-only remount, I/O error)."""
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("x")
        store.complete(t.ref)

        def broken(*_a, **_k):
            raise OSError(30, "Read-only file system")

        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("c1"))
        monkeypatch.setattr(MetadataStorage, "save_checkpoint", broken)   # the failure mark cannot be written either
        with pytest.raises(CheckpointDeleteFailed, match="Read-only file system|Permission denied"):
            store.delete(t.ref)

    def test_a_record_that_cannot_be_removed_after_the_bytes_went_is_a_failed_delete(self, store, monkeypatch):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(t.ref)

        def broken(*_a, **_k):
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(MetadataStorage, "delete_checkpoint", broken)
        with pytest.raises(CheckpointDeleteFailed, match="Input/output error"):
            store.delete(t.ref)
        assert not t.root.exists()   # the bytes are gone; only the record is left, and a retry removes it
        monkeypatch.undo()
        assert store.delete(t.ref) is True and store.get(t.ref) is None

    def test_the_expiry_sweep_survives_a_metadata_volume_that_is_failing(self, store, monkeypatch):
        t = store.begin_save("m", W, "c1", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.complete(t.ref)

        def broken(*_a, **_k):
            raise OSError(30, "Read-only file system")

        monkeypatch.setattr(MetadataStorage, "delete_checkpoint", broken)
        assert store.sweep_expired() == 0   # logged, not raised: sweep_forever has no try and would end for good

    def test_the_stored_error_and_the_response_do_not_carry_a_server_path(self, store, monkeypatch):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("x")
        store.complete(t.ref)
        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("c1"))
        with pytest.raises(CheckpointDeleteFailed) as caught:
            store.delete(t.ref)
        for text in (str(caught.value), store.get(t.ref)["error"]):
            assert str(store.base) not in text and "Permission denied" in text

    def test_a_checkpoint_that_stays_stuck_logs_one_line_per_sweep_not_a_traceback(self, store, monkeypatch, caplog):
        t = store.begin_save("m", W, "stuck", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.complete(t.ref)
        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("stuck"))
        with caplog.at_level("WARNING"):
            store.sweep_expired()
            store.sweep_expired()   # the second sweep finds a record that already says delete_failed
        assert not any(r.exc_info for r in caplog.records)
        assert any("Could not delete expired checkpoint" in r.getMessage() for r in caplog.records)

    def test_release_model_drops_only_ephemeral_records(self, store):
        keep = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(keep.ref)
        eph = store.begin_save("m", S, "m_1_x", options=SAVE_OPTIONS, persist=False, optimizer_config=ADAMW); store.complete(eph.ref)
        assert store.release_model("m") == 1
        assert store.get(keep.ref) and store.get(eph.ref) is None
        assert store.native_root("m").is_dir()

    def test_a_released_model_whose_checkpoints_are_gone_leaves_nothing(self, store):
        c = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(c.ref)
        assert store.delete(c.ref)
        store.release_model("m")
        assert store.model_ids() == []   # a kept counter would list "m" to every sweep for good


class TestBootSweep:
    def test_pending_rows_become_failed(self, store, tmp_path):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        done = store.begin_save("m", W, "c2", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(done.ref)
        fresh = CheckpointStore(store.base, MetadataStorage(tmp_path / "meta"))  # a restart
        assert fresh.sweep_pending() == 1
        with pytest.raises(CheckpointFailed, match="restarted"):
            fresh.require(t.ref)
        assert fresh.require(done.ref) == done.root
        assert fresh.sweep_pending() == 0

    def test_records_of_other_shapes_are_ignored(self, store):
        # a foreign json under the model's metadata dir is not a checkpoint record
        d = store.metadata.checkpoints_dir / "m"
        d.mkdir(parents=True)
        (d / "stray.json").write_text(json.dumps({"path": "tinker://m/weights/x"}))
        assert store.records("m") == [] and store.sweep_pending() == 0


class TestResave:
    """A save under the name of an existing checkpoint (the SDK's "latest" pattern) leaves that checkpoint whole
    until the new save completes."""

    def _saved(self, store, text, user_metadata=None):
        """A completed weights checkpoint "latest" of model m holding `text`."""
        options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=user_metadata)
        t = store.begin_save("m", W, "latest", options=options, optimizer_config=ADAMW)
        (t.root / "weights").write_text(text)
        store.complete(t.ref)
        return t

    def test_a_failed_resave_leaves_the_old_checkpoint_as_it_was(self, store):
        """begin_save removed the old bytes before the new save ran, so a re-save that failed lost both."""
        old = self._saved(store, "v1", user_metadata={"run": "first"})
        record = store.get(old.ref)
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        store.fail(new.ref, "disk full")
        assert (store.require(old.ref) / "weights").read_text() == "v1"
        assert store.get(old.ref) == record   # its status, counter and user_metadata, as before the re-save
        assert list((store.model_dir("m") / ".replaced").glob("*")) == []

    def test_a_failed_resave_consumes_its_own_counter(self, store):
        """Restoring step 1 used to free step 2 even though the backend could already have written iter_2."""
        old = self._saved(store, "v1")
        failed = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(failed.ref, "disk full")
        assert store.get(old.ref)["step"] == 1
        retry = self._saved(store, "v3")
        assert (old.step, failed.step, retry.step) == (1, 2, 3)

    @pytest.mark.parametrize("options", [SAVE_OPTIONS, TTL_OPTIONS], ids=["live", "expired-during-save"])
    def test_ttl_cannot_be_changed_on_a_pending_replacement(self, store, options):
        """A pending save, even one past its TTL, can roll back and lose an acknowledged change."""
        old = self._saved(store, "v1")
        assert store.set_ttl(old.ref, 3600)
        expiry = store.get(old.ref)["expires_at"]
        new = store.begin_save("m", W, "latest", options=options, optimizer_config=ADAMW)
        with pytest.raises(CheckpointPending):
            store.set_ttl(new.ref, None)
        store.fail(new.ref, "disk full")
        assert store.get(old.ref)["expires_at"] == expiry
        assert store.set_ttl(old.ref, None)

    def test_a_completed_resave_replaces_the_bytes_and_keeps_none_aside(self, store):
        """Catches a complete() that leaves the replaced checkpoint's bytes under .replaced/ for good."""
        self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("v2")
        store.complete(new.ref)
        assert [p.name for p in store.require(new.ref).iterdir()] == ["weights"]
        assert (store.require(new.ref) / "weights").read_text() == "v2"
        rec = store.get(new.ref)
        assert rec["step"] == 2 and "replaces" not in rec and "replaced_root" not in rec
        assert list((store.model_dir("m") / ".replaced").glob("*")) == []

    def test_a_resave_cut_off_by_a_restart_puts_the_old_checkpoint_back(self, store, tmp_path):
        """sweep_pending marked the interrupted re-save failed, and its begin_save had removed the old bytes."""
        old = self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        fresh = CheckpointStore(store.base, MetadataStorage(tmp_path / "meta"))  # a restart
        assert fresh.sweep_pending() == 1
        assert (fresh.require(old.ref) / "weights").read_text() == "v1"
        assert fresh.get(old.ref)["step"] == 1
        assert fresh.next_step("m") == 3   # the interrupted save could already have written step 2
        assert not (fresh.model_dir("m") / ".replaced").exists()

    def test_stuck_replaced_bytes_block_neither_completion_nor_boot(self, store, monkeypatch, caplog):
        """A failed cleanup is not a failed save, and retrying it at boot must not stop the server."""
        self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("v2")
        replaced = store.model_dir("m") / ".replaced"
        with monkeypatch.context() as m:
            m.setattr(shutil, "rmtree", _rmtree_stuck_on(store.get(new.ref)["replaced_root"]))
            store.complete(new.ref)
            assert any(replaced.iterdir()) and "Permission denied" in caplog.text
            caplog.clear()
            m.setattr(shutil, "rmtree", _rmtree_stuck_on(replaced.name))
            fresh = CheckpointStore(store.base, store.metadata)
            assert fresh.sweep_pending() == 0
            assert any(replaced.iterdir()) and "Permission denied" in caplog.text
            assert (fresh.require(new.ref) / "weights").read_text() == "v2"
        assert fresh.delete(new.ref)
        assert fresh.sweep_pending() == 0 and not replaced.exists()

    def test_a_crash_before_the_old_bytes_moved_aside_keeps_them(self, store, tmp_path, monkeypatch):
        """The pending record names bytes kept aside before they move; the restart must not take the root, which
        still holds them, for the new save's bytes."""
        old = self._saved(store, "v1")

        class Crash(BaseException):
            """The process dying here: no handler of the store's runs."""

        def crash(*_args):
            raise Crash
        monkeypatch.setattr(type(old.root), "rename", crash)
        with pytest.raises(Crash):
            store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        monkeypatch.undo()
        assert store.get(old.ref)["status"] == "pending"
        fresh = CheckpointStore(store.base, MetadataStorage(tmp_path / "meta"))
        assert fresh.sweep_pending() == 1
        assert (fresh.require(old.ref) / "weights").read_text() == "v1"

    def test_a_directory_that_cannot_be_prepared_puts_the_old_checkpoint_back_at_once(self, store, monkeypatch):
        """begin_save writes the pending record first; a move that raises would leave it pending, the name refused
        to every save, until a restart."""
        old = self._saved(store, "v1")
        record = store.get(old.ref)

        def stuck(*_args):
            raise OSError(5, "Input/output error")
        monkeypatch.setattr(type(old.root), "rename", stuck)
        with pytest.raises(OSError, match="Input/output error"):
            store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        monkeypatch.undo()
        assert store.get(old.ref) == record and (store.require(old.ref) / "weights").read_text() == "v1"

    def test_a_failed_rollback_does_not_mask_the_directory_error_or_lock_the_name(self, store, monkeypatch, caplog):
        """The directory move and the write restoring the old record can both fail. A retry must finish
        that rollback, not take the abandoned save for a live one or keep it as the next backup."""
        old = self._saved(store, "v1")

        def stuck(*_args):
            raise OSError(5, "move failed")

        def read_only(*_args):
            raise OSError(30, "rollback failed")

        with monkeypatch.context() as m:
            m.setattr(type(old.root), "rename", stuck)
            m.setattr(store, "fail", read_only)
            with pytest.raises(OSError, match="move failed"):
                store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert "rollback failed" in caplog.text
        retry = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(retry.ref, "save failed")
        assert (store.require(old.ref) / "weights").read_text() == "v1"
        assert store.get(old.ref)["step"] == 1

    def test_a_crash_after_the_old_bytes_came_back_keeps_them(self, store, tmp_path, monkeypatch):
        """fail() puts the bytes back before the record; repeating it after a crash between the two must not
        remove the bytes it already put back."""
        old = self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")

        def crash(*_args, **_kwargs):
            raise OSError(30, "Read-only file system")
        monkeypatch.setattr(MetadataStorage, "save_checkpoint", crash)
        with pytest.raises(OSError, match="Read-only file system"):
            store.fail(new.ref, "disk full")   # the bytes are back, the record could not be written
        monkeypatch.undo()
        assert (store.root(old.ref) / "weights").read_text() == "v1"
        fresh = CheckpointStore(store.base, MetadataStorage(tmp_path / "meta"))
        assert fresh.sweep_pending() == 1
        assert (fresh.require(old.ref) / "weights").read_text() == "v1"

    def test_a_rollback_that_fails_at_boot_leaves_the_record_pending_and_the_boot_going(
            self, store, tmp_path, monkeypatch, caplog):
        """sweep_pending let fail()'s error out of the lifespan, so the server failed to boot on every restart.
        The record it could not roll back stays pending for a later retry, which needs the kept bytes."""
        old = self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        other = store.begin_save("m2", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)

        def busy(*_args):
            raise OSError(16, "Device or resource busy")
        fresh = CheckpointStore(store.base, MetadataStorage(tmp_path / "meta"))   # a restart
        with monkeypatch.context() as m:
            m.setattr(type(old.root), "rename", busy)
            assert fresh.sweep_pending() == 1   # m2's save fails as before
        assert "Device or resource busy" in caplog.text
        assert fresh.get(other.ref)["status"] == "failed"
        kept = fresh.get(old.ref)["replaced_root"]
        assert fresh.get(old.ref)["status"] == "pending"
        assert (fresh.model_dir("m") / ".replaced" / kept / "weights").read_text() == "v1"
        assert (fresh.require(old.ref) / "weights").read_text() == "v1"   # the next read finishes the rollback
        assert fresh.get(old.ref)["step"] == 1 and not any((fresh.model_dir("m") / ".replaced").iterdir())

    def test_a_stale_pending_record_is_rolled_back_by_a_read(self, store, monkeypatch, caplog):
        """Only a save, delete or TTL change retried an abandoned rollback, so a read of a name whose old bytes
        were back got 425 until then. A read whose retry fails again still gets 425, and a live save is not
        rolled back by a read."""
        old = self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        with pytest.raises(CheckpointPending):
            store.require(new.ref)   # in flight
        with monkeypatch.context() as m:
            m.setattr(MetadataStorage, "save_checkpoint", _raises(OSError(30, "Read-only file system")))
            assert not store.try_fail(new.ref, "disk full")   # the bytes are back, the record is not
            with pytest.raises(CheckpointPending):
                store.require(old.ref)
        assert "Read-only file system" in caplog.text and store.get(old.ref)["status"] == "pending"
        assert (store.require(old.ref) / "weights").read_text() == "v1"
        assert store.get(old.ref)["status"] == "completed" and store.get(old.ref)["step"] == 1

    def test_a_save_in_flight_is_not_replaced(self, store):
        """With overwrite, a second save of a pending name took the place of the first; the first's complete()
        would then have settled the second's record."""
        pending = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (pending.root / "weights").write_text("in flight")
        with pytest.raises(CheckpointExists, match="still being saved"):
            store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert (pending.root / "weights").read_text() == "in flight" and store.get(pending.ref)["step"] == 1
