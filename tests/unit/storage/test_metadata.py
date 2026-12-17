"""MetadataStorage builds every path from ids that arrive in requests: each stays under its directory."""
import pytest

from tinkercloud.training.checkpoints.store import CheckpointKind, CheckpointSaveOptions, CheckpointStore
from tinkercloud.training.storage.metadata import MetadataReadError, MetadataStorage


@pytest.fixture
def storage(tmp_path):
    return MetadataStorage(tmp_path / "meta")


@pytest.mark.parametrize("call", [
    lambda s: s.load_training_run("../../etc/passwd"),
    lambda s: s.save_training_run("../outside", {}),
    lambda s: s.list_checkpoints(".."),
    lambda s: s.load_checkpoint("m", "../../x"),
    lambda s: s.save_checkpoint("../m", "c", {}),
    lambda s: s.delete_checkpoint("m/../..", "c"),
])
def test_an_id_that_leaves_its_directory_is_refused(storage, tmp_path, call):
    with pytest.raises(ValueError, match="leaves"):
        call(storage)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meta"]   # nothing written beside it


def test_ids_that_stay_inside_still_work(storage):
    storage.save_training_run("model_x_0123456789abcdef", {"base_model": "b"})
    assert storage.load_training_run("model_x_0123456789abcdef")["base_model"] == "b"
    assert storage.load_training_run("..") is None   # "...json": a file name inside the directory
    storage.save_checkpoint("model_x_0123456789abcdef", "weights--c1", {})
    [rec] = storage.list_checkpoints("model_x_0123456789abcdef")
    assert rec["checkpoint_name"] == "weights--c1"
    assert storage.delete_checkpoint("model_x_0123456789abcdef", "weights--c1")


@pytest.mark.parametrize("path, load, record", [
    (lambda s: s.training_runs_dir / "m.json", lambda s: s.load_training_run("m"), "training run m"),
    (lambda s: s.checkpoints_dir / "m" / "c.json", lambda s: s.load_checkpoint("m", "c"), "checkpoint m/c"),
])
def test_a_truncated_record_is_not_missing(storage, path, load, record):
    record_path = path(storage)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text("{")
    with pytest.raises(MetadataReadError, match=record):
        load(storage)


def test_a_missing_record_is_none(storage):
    assert storage.load_training_run("m") is None
    assert storage.load_checkpoint("m", "c") is None


# A record is replaced whole or not at all: it is how a checkpoint is found again.

@pytest.mark.parametrize("save, load", [
    (lambda s, d: s.save_checkpoint("m", "c", d), lambda s: s.load_checkpoint("m", "c")),
    (lambda s, d: s.save_training_run("m", d), lambda s: s.load_training_run("m")),
])
def test_a_write_that_fails_keeps_the_record_it_replaces(storage, save, load):
    save(storage, {"ttl": 60})
    with pytest.raises(TypeError):
        save(storage, {"ttl": object()})   # not JSON
    assert load(storage)["ttl"] == 60


def test_a_failed_rename_leaves_no_temp_file_and_the_old_record(storage, monkeypatch, tmp_path):
    storage.save_checkpoint("m", "c", {"ttl": 60})

    def refuse(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("tinkercloud.training.storage.metadata.os.replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        storage.save_checkpoint("m", "c", {"ttl": 1})
    monkeypatch.undo()
    assert storage.load_checkpoint("m", "c")["ttl"] == 60
    assert sorted(p.name for p in (tmp_path / "meta" / "checkpoints" / "m").iterdir()) == ["c.json"]


def test_a_saved_record_leaves_only_its_own_file(storage, tmp_path):
    storage.save_checkpoint("m", "c", {"ttl": 60})
    storage.save_checkpoint("m", "c", {"ttl": 30})
    assert sorted(p.name for p in (tmp_path / "meta" / "checkpoints" / "m").iterdir()) == ["c.json"]
    assert [r["ttl"] for r in storage.list_checkpoints("m")] == [30]


def test_a_temp_file_left_by_a_killed_write_is_swept_at_boot(storage, tmp_path):
    storage.save_training_run("model_x_0123456789abcdef", {"base_model": "b"})
    storage.save_checkpoint("m", "keep", {"v": 1})
    runs, ckpts = tmp_path / "meta" / "training_runs", tmp_path / "meta" / "checkpoints"
    (runs / ".deadbeef.tmp").write_text("{")
    (ckpts / "m" / ".cafe.tmp").write_text("{")
    (ckpts / "gone").mkdir()
    (ckpts / "gone" / ".f00d.tmp").write_text("{")   # the only thing in its model directory
    assert storage.sweep_temp_files() == 3
    assert sorted(p.name for p in runs.iterdir()) == ["model_x_0123456789abcdef.json"]
    assert sorted(p.name for p in ckpts.iterdir()) == ["m"]   # "gone" can be listed no more
    assert storage.load_checkpoint("m", "keep")["v"] == 1
    assert storage.sweep_temp_files() == 0


def test_a_record_whose_name_nearly_fills_the_filesystem_limit_can_still_be_written(storage):
    # the temp file must not be longer than the record's own name, or a name that fit before cannot be saved
    name = "c" * (255 - len(".json"))
    storage.save_checkpoint("m", name, {"ttl": 60})
    storage.save_checkpoint("m", name, {"ttl": 30})
    assert storage.load_checkpoint("m", name)["ttl"] == 30


def test_after_the_boot_sweep_a_model_that_was_listed_only_for_a_leftover_is_gone(storage, tmp_path):
    d = tmp_path / "meta" / "checkpoints" / "m"
    d.mkdir(parents=True)
    (d / ".beef.tmp").write_text("{")
    assert storage.list_checkpoints("m") == [] and d.exists()   # the directory exists only for the leftover
    storage.sweep_temp_files()
    assert not d.exists()


@pytest.mark.parametrize("payload", [b"{", b"\xff\xfe", b"[]"])
def test_listings_raise_metadata_read_error_on_unreadable_record(storage, payload):
    storage.save_training_run("good", {"base_model": "b"})
    (storage.training_runs_dir / "bad.json").write_bytes(payload)
    with pytest.raises(MetadataReadError, match="bad.json"):
        storage.list_training_runs(limit=10)

    storage.save_checkpoint("m", "good", {"step": 7})
    (storage.checkpoints_dir / "m" / "bad.json").write_bytes(payload)
    with pytest.raises(MetadataReadError, match="bad.json"):
        storage.list_checkpoints("m")


def test_checkpoint_sweeps_skip_damaged_model_and_continue(tmp_path):
    meta = MetadataStorage(tmp_path / "meta")
    store = CheckpointStore(tmp_path / "ckpts", meta)

    # One damaged model record alongside one pending and one expired healthy model.
    (meta.checkpoints_dir / "m_bad").mkdir(parents=True)
    (meta.checkpoints_dir / "m_bad" / "weights--broken.json").write_text("{")

    pending_ref = store.begin_save(
        "m_pending",
        CheckpointKind.WEIGHTS,
        "p1",
        options=CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None),
        optimizer_config={"type": "adamw"},
    ).ref
    expired_ref = store.begin_save(
        "m_expired",
        CheckpointKind.WEIGHTS,
        "e1",
        options=CheckpointSaveOptions(ttl_seconds=0, overwrite=True, user_metadata=None),
        optimizer_config={"type": "adamw"},
    ).ref
    store.complete(expired_ref)

    assert store.sweep_pending() == 1
    assert store.get(pending_ref)["status"] == "failed"

    assert store.sweep_expired() == 1
    assert store.get(expired_ref) is None


def test_list_skips_file_deleted_between_glob_and_open(storage, monkeypatch):
    storage.save_training_run("r_keep", {"model_id": "m1"})
    vanished_run = storage.save_training_run("r_gone", {"model_id": "m2"})
    storage.save_checkpoint("m1", "c_keep", {"step": 1})
    vanished_ckpt = storage.save_checkpoint("m1", "c_gone", {"step": 2})

    real_open = open
    vanish_targets = {vanished_run.resolve(), vanished_ckpt.resolve()}

    def unlink_on_open(path, *args, **kwargs):
        from pathlib import Path
        p = Path(path).resolve()
        if p in vanish_targets:
            p.unlink(missing_ok=True)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", unlink_on_open)

    runs = storage.list_training_runs(limit=10)
    assert [r["model_id"] for r in runs] == ["m1"]
    ckpts = storage.list_checkpoints("m1")
    assert [c["step"] for c in ckpts] == [1]
