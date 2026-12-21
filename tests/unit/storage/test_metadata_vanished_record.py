"""The listings leave out a record deleted between their glob and their sort."""
from pathlib import Path

from tinkercloud.training.storage.metadata import MetadataStorage


def test_a_record_deleted_after_the_glob_is_left_out_of_both_listings(tmp_path, monkeypatch):
    """Catches a sort that stats every globbed path: the vanished record raised FileNotFoundError."""
    storage = MetadataStorage(tmp_path / "meta")
    storage.save_training_run("r_keep", {"model_id": "m1"})
    storage.save_checkpoint("m1", "c_keep", {"step": 1})
    real_glob = Path.glob

    def glob_with_a_vanished_record(self, pattern):
        return [*real_glob(self, pattern), self / "gone.json"]

    monkeypatch.setattr(Path, "glob", glob_with_a_vanished_record)
    assert [r["model_id"] for r in storage.list_training_runs(limit=None)] == ["m1"]
    assert [c["step"] for c in storage.list_checkpoints("m1")] == [1]
