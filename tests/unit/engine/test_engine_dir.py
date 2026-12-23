"""An engine's state lives in its own directory under METADATA_DIR, locked while it runs: a second start of its
name exits before it serves; an earlier release's files at METADATA_DIR move into it in a one-engine deployment,
and refuse a start beside two or more engines."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from ..conftest import raw_command
from .support import KEY, REPO, SOURCE, done, engine, env, own_dir, started, traced


def _second_start(tmp, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "training.engine", "--name", "t", "--backend", "fake",
                           "--socket-dir", str(tmp)], cwd=str(REPO), env={**env(tmp), **extra},
                          capture_output=True, text=True, timeout=120)


def test_a_second_start_of_a_running_name_exits_naming_its_directory(tmp_path, records):
    """Catches a second start that purges the running engine's futures and sweeps its pending saves."""
    with engine(tmp_path) as (c, _):
        second = _second_start(tmp_path)
        assert second.returncode != 0 and str(own_dir(tmp_path)) in second.stderr, second.stderr[-3000:]
        assert len(list(tmp_path.glob("t.*.sock"))) == 1   # it never bound a socket, so never registered
        assert c.get("/health").status_code == 200
        assert list(asyncio.run(records.entries(SOURCE))) == ["weights--w"]


def _as_an_earlier_release_left_it(tmp, records) -> None:
    """Engine t's state as a release before the engine directory kept it: at METADATA_DIR itself, its records in JSON
    files, a checkpoint's bytes under its name, and nothing in the state server."""
    run, [entry] = asyncio.run(records.run(SOURCE)), asyncio.run(records.entries(SOURCE)).values()
    rec = json.loads(entry)["current"]
    os.renames(tmp / "ckpt" / SOURCE / rec.pop("dir"), tmp / "ckpt" / SOURCE / "weights" / "w")
    del rec["size_bytes"]
    for path, doc in [(f"training_runs/{SOURCE}.json", run), (f"checkpoints/{SOURCE}/weights--w.json", rec),
                      (f"checkpoints/{SOURCE}/counter.json", {"step": 1})]:
        (tmp / "meta" / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp / "meta" / path).write_text(json.dumps(doc))
    asyncio.run(raw_command(os.environ["TINKERCLOUD_STATE_URL"], b"FLUSHALL"))
    os.rename(own_dir(tmp) / "futures.db", tmp / "meta" / "futures.db")
    for name in ("futures.db-wal", "futures.db-shm"):
        if (own_dir(tmp) / name).exists():
            os.rename(own_dir(tmp) / name, tmp / "meta" / name)


def test_an_earlier_releases_files_move_into_the_engine_dir_and_its_checkpoint_still_loads(tmp_path, records):
    """Catches an upgrade that leaves the records behind: every saved checkpoint answers "not found"."""
    with engine(tmp_path) as (_, path):
        pass
    _as_an_earlier_release_left_it(tmp_path, records)
    with started(tmp_path) as c:
        assert not (tmp_path / "meta" / "training_runs").exists() and not (tmp_path / "meta" / "futures.db").exists()
        assert (own_dir(tmp_path) / "training_runs" / f"{SOURCE}.json").exists()
        load = {"session_id": "s2", "model_seq_id": 0, "path": path, "optimizer": False}
        done(c, c.post("/api/v1/load_weights", json=load, headers=KEY))
        assert traced(tmp_path, "load_checkpoint") == ["s2:train:0"]   # its record was found, and the load ran
        assert path == f"tinker://{SOURCE}/weights/w" and list(asyncio.run(records.entries(SOURCE))) == ["weights--w"]


def test_an_earlier_releases_files_refuse_an_engine_of_several(tmp_path, records):
    """Catches one engine of several taking files that may be another's."""
    with engine(tmp_path):
        pass
    _as_an_earlier_release_left_it(tmp_path, records)
    table = [{"name": "t", "backend": "fake", "base_models": ["fake/tiny"]},
             {"name": "u", "backend": "fake", "base_models": ["fake/other"]}]
    second = _second_start(tmp_path, TINKERCLOUD_ENGINES=json.dumps(table))
    assert second.returncode != 0 and str(tmp_path / "meta" / "training_runs") in second.stderr, second.stderr[-3000:]
    assert (tmp_path / "meta" / "training_runs").exists()


def test_the_single_process_binds_a_fresh_engine_socket_and_keeps_its_state_under_metadata_dir(tmp_path):
    """Catches the single process on the one fixed `engine.sock` (a refused connect on it would mark its next
    start DOWN too) or with its engine's files at METADATA_DIR itself."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "server.log"
    proc = subprocess.Popen([sys.executable, "-m", "training", "--backend", "fake", "--host", "127.0.0.1",
                             "--port", str(port)], cwd=str(REPO), env=env(tmp_path), stdout=open(log, "w"),
                            stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while "Registered with the gateway as fake" not in log.read_text():
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()[-3000:]
            time.sleep(0.2)
        [sock] = (tmp_path / "meta").glob("fake.*.sock")
        assert len(sock.name.split(".")[1]) == 12, sock.name
        assert (tmp_path / "meta" / "engines" / "fake" / "futures.db").exists()
        assert not (tmp_path / "meta" / "futures.db").exists() and not (tmp_path / "meta" / "training_runs").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=30)


_HOLD_AND_FORK = """
import os, sys, time
from pathlib import Path
from training.config import StorageConfig
from training.storage.engine_dir import EngineDir
own = EngineDir(StorageConfig(metadata_dir=Path(sys.argv[1])), "t", True)
if os.fork() == 0:          # an orphan the engine leaves behind: it outlives its parent
    time.sleep(30)
    os._exit(0)
os._exit(0)                 # the engine dies without closing its lock
"""


def test_the_lock_ends_with_the_engine_even_while_a_forked_child_lives(tmp_path):
    """Catches a lock a forked child inherits (flock): the restarted engine would be refused until the orphan
    is killed by hand."""
    holder = subprocess.run([sys.executable, "-c", _HOLD_AND_FORK, str(tmp_path / "meta")], cwd=str(REPO),
                            env=env(tmp_path), capture_output=True, text=True, timeout=60)
    assert holder.returncode == 0, holder.stderr[-3000:]
    with engine(tmp_path) as (c, _):   # the orphan still sleeps
        assert c.get("/health").status_code == 200


def test_checkpoint_bytes_inside_a_record_directory_are_refused_at_config_load(tmp_path):
    """Catches an engine start that moves every checkpoint's bytes with the records: METADATA_DIR=/data and the
    checkpoint base at its /data/checkpoints default put both in one directory."""
    from pydantic import ValidationError

    from training.config import StorageConfig
    for base in (tmp_path / "checkpoints", tmp_path / "training_runs" / "x"):
        with pytest.raises(ValidationError, match="give it a directory apart"):
            StorageConfig(metadata_dir=tmp_path, checkpoint_base=base)
    assert StorageConfig(metadata_dir=tmp_path / "meta", checkpoint_base=tmp_path / "checkpoints")


def test_an_engine_name_is_checked_before_its_directory_is_made(tmp_path):
    """Catches a single process with a bad engine name creating engines/<name>/ (or, with `..`, a directory
    outside it) and moving an earlier release's files there before the name is refused."""
    from training.config import StorageConfig
    for name in ("Nemo-RL", "../x"):
        with pytest.raises(ValueError, match="engine name"):
            StorageConfig(metadata_dir=tmp_path).engine_dir(name)
    assert not (tmp_path / "engines").exists() and not (tmp_path / "x").exists()
