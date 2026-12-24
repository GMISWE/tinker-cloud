"""Taking over an earlier release's JSON records: everything once, or nothing."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import CheckpointRef, CheckpointSaveOptions, CheckpointStore
from tinkercloud.training.config import StorageConfig
from tinkercloud.training.config import EngineEntry, EnginesTable
from tinkercloud.training.state import json_records
from tinkercloud.training.state.records import Records

from ..conftest import raw_command

RUN = {"training_run_id": "m", "base_model": "b", "created_at": "2026-01-01T00:00:00", "is_lora": True, "lora_rank": 2,
       "last_request_time": "2026-01-01T00:00:00"}


def record(name, status="completed", kind="weights", **more):
    return {"model_id": "m", "kind": kind, "name": name, "status": status, "step": 1, "ephemeral": False,
            "created_at": "2026-01-01T00:00:00", "expires_at": None, **more}


@pytest.fixture
def old(tmp_path, state_server):
    """(write a record file, write a checkpoint file, the storage configuration) of engine `e`'s earlier release."""
    storage = StorageConfig(metadata_dir=tmp_path / "meta", checkpoint_base=tmp_path / "ckpt", state_url=state_server)

    def put(path, doc):
        file = storage.engine_dir("e") / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(doc if isinstance(doc, str) else json.dumps(doc))

    def files(path, data):
        file = tmp_path / "ckpt" / "m" / path
        file.mkdir(parents=True)
        (file / "f").write_bytes(data)
    return put, files, storage


def snapshot(root):
    return {os.path.join(d, f): open(os.path.join(d, f), "rb").read() for d, _, fs in os.walk(root) for f in fs}


def test_everything_comes_over_once_and_the_files_stay(old, records):
    put, files, storage = old
    put("training_runs/m.json", RUN)
    put("checkpoints/m/weights--a.b.json", record("a.b"))
    put("checkpoints/m/weights--f.json", record("f", "failed", error="disk full", step=2))
    put("checkpoints/m/counter.json", {"step": 7, "created_at": "x"})
    put("checkpoints/m/legacy.json", {"path": "/an/older/layout"})
    put("checkpoints/n/weights--z.json", {**record("z", step=4), "model_id": "n"})
    files("weights/a.b", b"12345")
    before = snapshot(storage.metadata_dir)

    async def main():
        assert await json_records.waiting(records, storage) == [storage.engine_dir("e")]
        assert sorted(await asyncio.gather(*(json_records.take_over(records, storage, "e") for _ in range(5)))) == [False] * 4 + [True]
        assert await json_records.waiting(records, storage) == []
        store = CheckpointStore(storage.checkpoint_base, records, "e")
        ref = CheckpointRef.make("m", CheckpointKind.WEIGHTS, "a.b")
        rec = await store.require(ref)
        assert rec["size_bytes"] == 5 and list(await store.files(ref)) == ["f"] and await records.run("m") == RUN
        assert await records.next_step("m") == 8 and await records.next_step("n") == 5
        assert {r["name"]: r["status"] for r in await store.list("m")} == {"a.b": "completed", "f": "failed"}
        assert await store.delete(ref)                # a later start does not bring it back
        assert not await json_records.take_over(records, storage, "e") and await store.get(ref) is None
        assert await store.remove_dropped(older_than_s=-1) == 1 and not (storage.checkpoint_base / "m/weights/a.b").exists()
    asyncio.run(main())
    assert snapshot(storage.metadata_dir) == before


@pytest.mark.parametrize("moved", [True, False])
def test_an_interrupted_overwrite_comes_over_as_the_checkpoint_it_was_replacing(old, records, moved):
    put, files, storage = old
    put("checkpoints/m/weights--c.json", record("c", "pending", step=2, replaced_root="k", replaces=record("c")))
    files(".replaced/k" if moved else "weights/c", b"old")
    if moved:
        files("weights/c", b"part of the new")

    async def main():
        await json_records.take_over(records, storage, "e")
        store = CheckpointStore(storage.checkpoint_base, records, "e")
        assert await store.fail_unfinished() == 1
        await store.remove_dropped(older_than_s=-1)
        ref = CheckpointRef.make("m", CheckpointKind.WEIGHTS, "c")
        rec = await store.require(ref)
        assert rec["step"] == 1 and (await store.files(ref))["f"].read_bytes() == b"old"
        assert (storage.checkpoint_base / "m/weights/c").exists() is not moved
    asyncio.run(main())


@pytest.mark.parametrize("text", ["{", "[]", "", "\x00", "[" * 100000, "{}", '{"created_at": 5}',
                                  '{"created_at": "2026-01-01T00:00:00"}'],
                         ids=["cut", "list", "empty", "nul", "deep", "no-fields", "bad-time", "only-a-time"])
def test_a_file_that_holds_no_record_is_named_and_nothing_comes_over(old, records, text):
    put, _, storage = old
    put("training_runs/m.json", RUN)
    put("training_runs/bad.json", text)

    async def main():
        with pytest.raises(json_records.RecordsUnreadable, match="bad.json"):
            await json_records.take_over(records, storage, "e")
        assert await records.run("m") is None and not await records.taken_over("e")
    asyncio.run(main())


@pytest.mark.parametrize("text", ['["path"]', '"/some/path"'])
def test_a_checkpoint_file_that_holds_no_object_stops_the_import(old, records, text):
    """Catches one that has "path" in it taken for a record of the older layout, and left out without a word."""
    put, _, storage = old
    put("checkpoints/m/weights--c.json", text)

    async def main():
        with pytest.raises(json_records.RecordsUnreadable, match="weights--c.json"):
            await json_records.take_over(records, storage, "e")
    asyncio.run(main())


@pytest.mark.parametrize("change", [{"created_at": None}, {"created_at": "soon"}, {"model_id": None}, {"kind": "odd"},
                                    {"kind": None}, {"name": None}, dict.fromkeys(record("c")), {"status": "odd"}, {"expires_at": "2026-01-01"}], ids=str)
def test_a_checkpoint_no_list_could_show_stops_the_import(old, records, change):
    """It came over, and every list answered 500 from then on: the file is not read again."""
    put, _, storage = old
    doc = {**record("c"), **change}
    put("checkpoints/m/weights--c.json", {name: value for name, value in doc.items() if value is not None or name not in change})

    async def main():
        with pytest.raises(json_records.RecordsUnreadable, match="weights--c.json"):
            await json_records.take_over(records, storage, "e")
        assert not await records.taken_over("e")
    asyncio.run(main())


def test_many_records_come_over_in_one_write(old, records):
    put, _, storage = old
    for i in range(3000):
        put(f"training_runs/m{i}.json", {**RUN, "training_run_id": f"m{i}"})
        put(f"checkpoints/m{i}/weights--c.json", {**record("c"), "model_id": f"m{i}"})

    async def main():
        assert await json_records.take_over(records, storage, "e")
        assert (await records.page_of_runs(1, 0))[1] == 3000 and len(await records.models("e")) == 3000
    asyncio.run(main())


def test_a_save_over_a_checkpoint_that_had_no_files_does_not_come_over_as_complete(old, records):
    put, files, storage = old
    put("checkpoints/m/weights--c.json", record("c", "pending", step=2, replaced_root=None, replaces=record("c")))
    files("weights/c", b"part of the new")

    async def main():
        await json_records.take_over(records, storage, "e")
        store = CheckpointStore(storage.checkpoint_base, records, "e")
        assert await store.fail_unfinished() == 1
        assert [r["status"] for r in await store.list("m")] == ["failed"]
    asyncio.run(main())


def test_of_other_engines_directories_only_a_stopped_retired_ones_comes_over(old, records):
    """A running engine of the earlier release goes on writing files, which no later start would read."""
    put, _, storage = old
    put("training_runs/m.json", RUN)
    hold = ("import fcntl, sys; f = open(sys.argv[1], 'w'); fcntl.lockf(f, fcntl.LOCK_EX); print('held', flush=True); sys.stdin.read()")
    table = EnginesTable(entries=[EngineEntry(name="e", backend="fake")])

    async def main():
        await json_records.take_over_retired(records, storage, "e", None)     # its own: the caller's to do
        await json_records.take_over_retired(records, storage, "new", table)  # the table's engine will start
        with subprocess.Popen([sys.executable, "-c", hold, str(storage.engine_dir("e") / ".lock")],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as running:
            assert running.stdout.readline() == b"held\n"
            await json_records.take_over_retired(records, storage, "new", None)
            assert await json_records.waiting(records, storage) == [storage.engine_dir("e")]
            running.stdin.close()
        put("training_runs/bad.json", "{")
        await json_records.take_over_retired(records, storage, "new", None)   # logged; the engine starts
        assert await records.run("m") is None
        (storage.engine_dir("e") / "training_runs/bad.json").unlink()
        await json_records.take_over_retired(records, storage, "new", None)
        assert await records.run("m") == RUN and await json_records.waiting(records, storage) == []
    asyncio.run(main())


def test_a_retired_engines_checkpoints_are_settled_and_swept_by_the_engine_that_takes_them_over(old, records):
    """No engine of its name starts again: its unfinished save read as pending, and its expired files stayed, for ever."""
    put, files, storage = old
    put("checkpoints/m/weights--c.json", record("c", "pending", step=2, replaced_root="k", replaces=record("c")))
    put("checkpoints/m/weights--gone.json", record("gone", expires_at="2026-01-02T00:00:00+00:00"))
    files(".replaced/k", b"old")
    files("weights/gone", b"expired")

    async def main():
        await json_records.take_over_retired(records, storage, "new", None)
        store = CheckpointStore(storage.checkpoint_base, records, "new")
        assert await store.fail_unfinished() == 1
        assert (await store.require(CheckpointRef.make("m", CheckpointKind.WEIGHTS, "c")))["step"] == 1
        assert await store.sweep_expired() == 1
        await store.remove_dropped(older_than_s=-1)
        assert not (storage.checkpoint_base / "m/weights/gone").exists()
    asyncio.run(main())


def test_what_is_no_engines_directory_neither_stops_a_start_nor_holds_the_lists(old, records):
    """An operator's copy of a directory, a stray file, and a directory of an engine that kept no records."""
    put, _, storage = old
    put("training_runs/m.json", RUN)
    engines = storage.metadata_dir / "engines"
    shutil.copytree(engines / "e", engines / "e.bak")
    (engines / ".DS_Store").write_text("")
    (engines / "empty").mkdir()

    async def main():
        await json_records.take_over_retired(records, storage, "new", None)
        assert await records.run("m") == RUN and await json_records.waiting(records, storage) == []
    asyncio.run(main())


def test_what_a_retired_engine_left_in_the_state_server_is_kept_by_the_engine_that_starts(old, records):
    """An engine renamed after the import, or made since: its records have no files to come over from."""
    _, _, storage = old
    storage.engine_dir("e").mkdir(parents=True)
    options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)

    async def main():
        gone, store = (CheckpointStore(storage.checkpoint_base, records, name) for name in ("e", "new"))
        first = await gone.begin_save("m", CheckpointKind.WEIGHTS, "c", options=options, optimizer_config={"type": "adamw"})
        await gone.complete(first)
        dropped = await gone.begin_save("m", CheckpointKind.WEIGHTS, "d", options=options, optimizer_config={"type": "adamw"})
        await gone.complete(dropped)
        assert await gone.delete(dropped.ref)
        await gone.begin_save("m", CheckpointKind.WEIGHTS, "c", options=options, optimizer_config={"type": "adamw"})
        await json_records.take_over_retired(records, storage, "new", EnginesTable(entries=[EngineEntry(name="e", backend="fake")]))
        assert await store.fail_unfinished() == 0     # the table's engine starts again, and does it itself
        await json_records.take_over_retired(records, storage, "new", None)
        assert await store.fail_unfinished() == 1 and (await store.require(first.ref))["step"] == 1
        assert await store.remove_dropped(older_than_s=-1) == 2 and not dropped.root.exists() and first.root.exists()
    asyncio.run(main())


def test_an_engine_starts_while_the_state_servers_memory_is_full(tmp_path, own_state_server):
    """Its start is what frees memory again: only it deletes its checkpoints."""
    url, _, _ = own_state_server
    storage = StorageConfig(metadata_dir=tmp_path / "meta", checkpoint_base=tmp_path / "ckpt", state_url=url)
    for name in ("e", "empty"):
        storage.engine_dir(name).mkdir(parents=True)
    options = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)

    async def main():
        records = Records(url)
        died = {name: await CheckpointStore(storage.checkpoint_base, records, name).begin_save(
            f"m_{name}", CheckpointKind.WEIGHTS, "c", options=options, optimizer_config={"type": "adamw"}) for name in ("e", "new")}
        await raw_command(url, b"CONFIG", b"SET", b"maxmemory", b"1")
        await json_records.take_over_retired(records, storage, "new", None)
        store = CheckpointStore(storage.checkpoint_base, records, "new")
        await store.fail_unfinished()
        await raw_command(url, b"CONFIG", b"SET", b"maxmemory", b"0")
        await store.record_failures()
        assert (await store.get(died["new"].ref))["status"] == "failed"
        await json_records.take_over_retired(records, storage, "new", None)   # the next start
        assert await store.fail_unfinished() == 1 and (await store.get(died["e"].ref))["status"] == "failed"
    asyncio.run(main())


def test_files_an_earlier_release_wrote_after_the_import_are_named(old, records, caplog):
    """A deployment went back to that release for a while: its runs of that time are in no list."""
    put, _, storage = old
    put("training_runs/m.json", RUN)

    async def main():
        assert await json_records.take_over(records, storage, "e")
        await json_records.take_over(records, storage, "e")
        assert caplog.records == []
        put("training_runs/later.json", RUN)
        os.utime(storage.engine_dir("e") / "training_runs/later.json", (time.time() + 60,) * 2)
        assert not await json_records.take_over(records, storage, "e")
        assert "later.json" in caplog.text and "m.json" not in caplog.text
    asyncio.run(main())
