"""The checkpoint store: identity <-> directory, the per-model counter, the
pending/completed/failed record and what a reader is allowed to see.

`store` runs each call to its end (conftest); calls that overlap: test_save_protocol.py."""
import shutil

import pytest
from tinkercloud_state_client import StateUnavailable

from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import (
    CheckpointExists,
    CheckpointFailed,
    CheckpointKindMismatch,
    CheckpointNotFound,
    CheckpointPending,
    CheckpointRef,
    CheckpointSaveOptions,
    InvalidCheckpointPath,
)

from ..conftest import restarted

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
        store.complete(t)
        with pytest.raises(InvalidCheckpointPath, match="record filename"):
            store.begin_save("m", kind, name + "x", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert store.require(t.ref) == t.root
        assert list(t.root.parent.iterdir()) == [t.root]

    def test_long_name_does_not_remove_existing_checkpoint(self, store):
        # The bug: begin_save removed the old directory before the write failed.
        ok = CheckpointRef.make("m", W, "ok-name")
        t = store.begin_save("m", W, "ok-name", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(t)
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
    def test_a_saves_directory_and_the_native_area_are_the_models(self, store):
        a, b = (store.begin_save("m", kind, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW) for kind in (W, S))
        assert a.root != b.root and a.root.name == b.root.name == "c1"
        assert a.root.parents[1] == b.root.parents[1] == store.base / "m" / "saves"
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
        store.complete(t)
        assert store.require(t.ref) == t.root
        assert store.get(t.ref)["completed_at"]

    def test_failed_save_is_visible_as_failed(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(t, "disk full")
        with pytest.raises(CheckpointFailed, match="disk full"):
            store.require(t.ref)

    def test_counter_is_monotonic_across_failures_deletes_and_overwrites(self, store):
        a = store.begin_save("m", W, "a", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(a)
        b = store.begin_save("m", W, "b", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.fail(b, "x")
        assert (a.step, b.step) == (1, 2)
        store.delete(a.ref)
        c = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(c)
        assert c.step == 3                      # deleted a's 1 and failed b's 2 are never reused
        again = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW)   # same name saved twice: new counter, new directory
        assert again.step == 4 and again.root != c.root and not any(again.root.iterdir())
        s = store.begin_save("m", S, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(s)
        assert s.step == 5                      # one counter per model, both kinds
        assert store.next_step("other") == 1    # per model

    def test_counter_is_not_reused_after_the_newest_save_is_deleted(self, store):
        a = store.begin_save("m", W, "a", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(a)
        b = store.begin_save("m", W, "b", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(b)
        assert store.delete(b.ref)
        c = store.begin_save("m", W, "c", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert c.step == 3                      # b's 2 named b's native artifact; a later save must not take it

    def test_counter_is_not_reused_after_every_checkpoint_expired(self, store):
        x = store.begin_save("m", W, "x", options=TTL_OPTIONS, optimizer_config=ADAMW); store.complete(x)
        assert store.sweep_expired() == 1       # the model now has no record at all
        y = store.begin_save("m", W, "y", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert y.step == 2
        assert store.list("m") == [{**store.get(y.ref), "uri": y.ref.uri}]   # the counter is not listed as a checkpoint

    def test_begin_replaces_stale_bytes_under_the_same_name(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "old").write_text("x")
        store.complete(t)
        t2 = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert not (t2.root / "old").exists()

    def test_begin_refuses_an_existing_name_without_overwrite(self, store):
        options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata={"run": "first"})
        t = store.begin_save("m", W, "c1", options=options, optimizer_config=ADAMW)
        (t.root / "weights").write_text("old")
        store.complete(t)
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
        store.fail(failed, "disk full")
        retry = store.begin_save("m", W, "failed", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert store.get(retry.ref)["status"] == "pending"

        expired = store.begin_save("m", W, "expired", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.complete(expired)
        assert store.set_ttl(expired.ref, 0)
        retry = store.begin_save("m", W, "expired", options=NO_OVERWRITE, optimizer_config=ADAMW)
        assert store.get(retry.ref)["status"] == "pending"

    def test_ephemeral_save_has_no_step_no_root_and_is_not_listed(self, store):
        t = store.begin_save("m", S, "m_1_abcd", options=SAVE_OPTIONS, persist=False, weight_version=2, optimizer_config=ADAMW)
        assert t.step is None and t.root is None and not store.model_dir("m").exists()
        store.complete(t)
        assert store.get(t.ref)["ephemeral"] is True
        assert store.list("m") == []
        assert store.next_step("m") == 1        # consumed nothing


class TestReads:
    def test_require_checks_kind(self, store):
        t = store.begin_save("m", S, "s1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(t)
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
        store.complete(t)
        p = store.begin_save("m", W, "c2", options=SAVE_OPTIONS, optimizer_config=ADAMW)      # still pending: listed, marked
        [c2, c1] = store.list("m")
        assert c1["uri"] == t.ref.uri and c1["size_bytes"] == 5 and c1["status"] == "completed"
        assert c2["uri"] == p.ref.uri and c2["status"] == "pending"

    def test_expired_checkpoint_is_hidden_but_counted_until_swept(self, store):
        t = store.begin_save("m", W, "expired", options=TTL_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_bytes(b"12345")
        store.complete(t)
        with pytest.raises(CheckpointNotFound, match="expired"):
            store.require(t.ref)
        assert store.list("m") == []
        assert store.get(t.ref) is not None and t.root.is_dir()
        assert store.usage() == (1, 5)
        assert store.sweep_expired() == 1
        assert store.get(t.ref) is None and store.usage() == (0, 0)
        assert store.remove_dropped(older_than_s=-1) == 1 and not t.root.exists()

    def test_pending_and_failed_checkpoints_remain_listed_past_their_ttl(self, store):
        p = store.begin_save("m", W, "pending", options=TTL_OPTIONS, optimizer_config=ADAMW)
        f = store.begin_save("m", W, "failed", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.fail(f, "disk full")
        assert {(c["uri"], c["status"]) for c in store.list("m")} == {
            (p.ref.uri, "pending"), (f.ref.uri, "failed"),
        }


class TestDeletion:
    def test_delete_removes_record_and_bytes_but_not_native(self, store):
        native = store.native_root("m")
        (native / "iter_0000001").mkdir()
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("x")
        store.complete(t)
        assert store.delete(t.ref) is True
        assert store.get(t.ref) is None
        assert store.remove_dropped(older_than_s=-1) == 1 and not t.root.exists()
        assert (native / "iter_0000001").is_dir()

    def test_a_checkpoint_still_being_saved_is_not_deleted(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (t.root / "blob").write_text("half")
        with pytest.raises(CheckpointPending, match="cannot be deleted yet"):
            store.delete(t.ref)
        assert (t.root / "blob").is_file() and store.get(t.ref)["status"] == "pending"
        store.complete(t)   # the backend finishing afterwards finds the record it expects
        assert store.require(t.ref) == t.root
        assert store.delete(t.ref) is True

    def test_a_directory_that_stays_stuck_logs_one_line_per_pass_not_a_traceback(self, store, monkeypatch, caplog):
        t = store.begin_save("m", W, "stuck", options=TTL_OPTIONS, optimizer_config=ADAMW)
        store.complete(t)
        monkeypatch.setattr(shutil, "rmtree", _rmtree_stuck_on("stuck"))
        assert store.sweep_expired() == 1
        with caplog.at_level("WARNING"):
            assert store.remove_dropped(older_than_s=-1) == store.remove_dropped(older_than_s=-1) == 0
        assert not any(r.exc_info for r in caplog.records)
        assert len([r for r in caplog.records if "Permission denied" in r.getMessage()]) == 2

    def test_release_model_drops_only_ephemeral_records(self, store):
        keep = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(keep)
        eph = store.begin_save("m", S, "m_1_x", options=SAVE_OPTIONS, persist=False, optimizer_config=ADAMW); store.complete(eph)
        assert store.release_model("m") == 1
        assert store.get(keep.ref) and store.get(eph.ref) is None
        assert store.native_root("m").is_dir()

    def test_a_released_model_whose_checkpoints_are_gone_leaves_nothing(self, store):
        c = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(c)
        assert store.delete(c.ref)
        store.release_model("m")
        store.remove_dropped(older_than_s=-1)
        assert store.key_count() == 0   # a kept counter would stay for good


class TestBootSweep:
    def test_pending_rows_become_failed(self, store):
        t = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        done = store.begin_save("m", W, "c2", options=SAVE_OPTIONS, optimizer_config=ADAMW); store.complete(done)
        fresh = restarted(store)
        assert fresh.fail_unfinished() == 1
        with pytest.raises(CheckpointFailed, match="restarted"):
            fresh.require(t.ref)
        assert fresh.require(done.ref) == done.root
        assert fresh.fail_unfinished() == 0


class TestResave:
    """A save under the name of an existing checkpoint (the SDK's "latest" pattern) leaves that checkpoint whole
    until the new save completes."""

    def _saved(self, store, text, user_metadata=None):
        """A completed weights checkpoint "latest" of model m holding `text`."""
        options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=user_metadata)
        t = store.begin_save("m", W, "latest", options=options, optimizer_config=ADAMW)
        (t.root / "weights").write_text(text)
        store.complete(t)
        return t

    def test_a_failed_resave_leaves_the_old_checkpoint_as_it_was(self, store):
        """begin_save removed the old bytes before the new save ran, so a re-save that failed lost both."""
        old = self._saved(store, "v1", user_metadata={"run": "first"})
        record = store.get(old.ref)
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        store.fail(new, "disk full")
        assert (store.require(old.ref) / "weights").read_text() == "v1"
        assert store.get(old.ref) == record   # its status, counter and user_metadata, as before the re-save
        assert store.remove_dropped(older_than_s=-1) == 1 and len(list((store.model_dir("m") / "saves").iterdir())) == 1

    def test_a_failed_resave_consumes_its_own_counter(self, store):
        """Restoring step 1 used to free step 2 even though the backend could already have written iter_2."""
        old = self._saved(store, "v1")
        failed = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(failed, "disk full")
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
        store.fail(new, "disk full")
        assert store.get(old.ref)["expires_at"] == expiry
        assert store.set_ttl(old.ref, None)

    def test_a_completed_resave_replaces_the_bytes_and_keeps_none_aside(self, store):
        """Catches a complete() that leaves the replaced checkpoint's bytes on disk for good."""
        self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("v2")
        store.complete(new)
        assert [p.name for p in store.require(new.ref).iterdir()] == ["weights"]
        assert (store.require(new.ref) / "weights").read_text() == "v2"
        rec = store.get(new.ref)
        assert rec["step"] == 2
        assert store.remove_dropped(older_than_s=-1) == 1 and len(list((store.model_dir("m") / "saves").iterdir())) == 1

    def test_a_resave_cut_off_by_a_restart_puts_the_old_checkpoint_back(self, store):
        """fail_unfinished marked the interrupted re-save failed, and its begin_save had removed the old bytes."""
        old = self._saved(store, "v1")
        new = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (new.root / "weights").write_text("half of v2")
        fresh = restarted(store)
        assert fresh.fail_unfinished() == 1
        assert (fresh.require(old.ref) / "weights").read_text() == "v1"
        assert fresh.get(old.ref)["step"] == 1
        assert fresh.next_step("m") == 3   # the interrupted save could already have written step 2
        assert fresh.remove_dropped(older_than_s=-1) == 1 and not new.root.exists()

    def test_a_directory_that_cannot_be_prepared_puts_the_old_checkpoint_back_at_once(self, store, monkeypatch):
        """begin_save writes the pending record first; a mkdir that raises would leave it pending, the name refused
        to every save, until a restart."""
        old = self._saved(store, "v1")
        record = store.get(old.ref)

        def stuck(*_args, **_kwargs):
            raise OSError(5, "Input/output error")
        monkeypatch.setattr(type(old.root), "mkdir", stuck)
        with pytest.raises(OSError, match="Input/output error"):
            store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        monkeypatch.undo()
        assert store.get(old.ref) == record and (store.require(old.ref) / "weights").read_text() == "v1"

    def test_a_failed_rollback_does_not_mask_the_directory_error_or_lock_the_name(self, store, monkeypatch, caplog):
        """The new directory and the write that takes the save back can both fail. The background's next pass must take
        it back, or the name stays refused until a restart."""
        old = self._saved(store, "v1")

        def stuck(*_args, **_kwargs):
            raise OSError(5, "mkdir failed")

        async def unanswered(*_args):
            raise StateUnavailable("rollback failed")

        with monkeypatch.context() as m:
            m.setattr(type(old.root), "mkdir", stuck)
            m.setattr(store.real, "fail", unanswered)
            with pytest.raises(OSError, match="mkdir failed"):
                store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert "rollback failed" in caplog.text
        store.record_failures()
        retry = store.begin_save("m", W, "latest", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        store.fail(retry, "save failed")
        assert (store.require(old.ref) / "weights").read_text() == "v1"
        assert store.get(old.ref)["step"] == 1

    def test_a_save_in_flight_is_not_replaced(self, store):
        """With overwrite, a second save of a pending name took the place of the first; the first's complete()
        would then have settled the second's record."""
        pending = store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        (pending.root / "weights").write_text("in flight")
        with pytest.raises(CheckpointExists, match="still being saved"):
            store.begin_save("m", W, "c1", options=SAVE_OPTIONS, optimizer_config=ADAMW)
        assert (pending.root / "weights").read_text() == "in flight" and store.get(pending.ref)["step"] == 1
