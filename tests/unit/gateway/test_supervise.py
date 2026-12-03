"""`python -m training.gateway --workers 2` under its spawn supervisor: a killed worker is replaced and
the listeners keep answering; SIGTERM stops every worker; a fault every worker would hit at start stops the
parent before it spawns; a killed parent takes its workers with it; the workers run on the parent's
configuration, CLI overrides included."""
import os
import pickle
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from training import config as config_module
from training.gateway import __main__ as gateway_main

from .test_workers import KEY, REPO, _env, _free_port, _fresh, _wait


def _workers(pid: int) -> list:
    """The parent's spawned children (multiprocessing's spawn_main in their command line)."""
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    return sorted(int(c) for c in children
                  if b"spawn_main" in Path(f"/proc/{c}/cmdline").read_bytes())


def _running(pid: int) -> bool:
    """Whether `pid` runs: a zombie (dead, unreaped because its parent is gone and the container's init does not
    reap) has stopped."""
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def _serving(log: Path, pids: list) -> bool:
    text = log.read_text()
    return all(f"gateway: worker {pid} serving" in text for pid in pids)


def _start(tmp: Path, env: dict):
    port, sock, log = _free_port(), tmp / "gw.sock", tmp / "gateway.log"
    proc = subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(port),
                             "--control-socket", str(sock), "--workers", "2"],
                            cwd=str(REPO), env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    return proc, port, sock, log


def _engines_list(sock: Path) -> int:
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(sock)), base_url="http://gateway", timeout=5,
                      headers={"X-API-Key": KEY}) as eng:
        return eng.get("/engines").status_code


def test_a_killed_worker_is_replaced_and_sigterm_stops_them_all(tmp_path):
    """Catches a dead worker left unreplaced and a stop that leaves a worker behind."""
    proc, port, sock, log = _start(tmp_path, _env(tmp_path))
    try:
        _wait(proc, lambda: len(_workers(proc.pid)) == 2 and _serving(log, _workers(proc.pid)), log)
        first = _workers(proc.pid)
        os.kill(first[0], signal.SIGKILL)
        _wait(proc, lambda: len(_workers(proc.pid)) == 2 and first[0] not in _workers(proc.pid)
              and _serving(log, _workers(proc.pid)), log, timeout=20)
        _wait(proc, lambda: all(_fresh(port, "GET", "/health").status_code == 503 for _ in range(10))
              and all(_engines_list(sock) == 200 for _ in range(10)), log)
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600
        workers = _workers(proc.pid)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0, log.read_text()[-3000:]
        assert [w for w in workers if _running(w)] == []
    finally:
        if proc.poll() is None:
            proc.kill()


def test_a_shared_file_that_cannot_be_opened_stops_the_parent_before_it_spawns(tmp_path):
    """Catches the parent preflight gone: each spawned worker would fail at start and be replaced, forever."""
    (tmp_path / "meta").write_text("a file where the metadata directory should be")
    proc, _port, _sock, log = _start(tmp_path, _env(tmp_path))
    try:
        assert proc.wait(timeout=30) == 1
        text = log.read_text()
        assert str(tmp_path / "meta") in text and "spawn_main" not in text and "Started" not in text, text[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()


def test_the_workers_get_the_parents_configuration_with_its_cli_overrides(tmp_path, monkeypatch):
    """Catches a worker that rebuilds its configuration from the environment and loses `--pool` and `--client`:
    what `supervise` gets is what spawn pickles into each worker."""
    started = {}

    def recording(config, sdk, control):
        started.update(config=config, sockets=[sdk, control])
        return 0
    monkeypatch.setattr(gateway_main, "supervise", recording)
    monkeypatch.setattr(config_module, "_config", None)   # main sets the process-wide config; restored after
    monkeypatch.setenv("METADATA_DIR", str(tmp_path / "meta"))
    with pytest.raises(SystemExit) as exited:
        gateway_main.main(["--host", "127.0.0.1", "--port", str(_free_port()), "--control-socket", str(tmp_path / "gw.sock"),
                           "--workers", "2", "--pool", "7", "--client", "httpx"])
    assert exited.value.code == 0
    config = pickle.loads(pickle.dumps(started["config"]))
    assert (config.gateway.pool_size, config.gateway.client, config.gateway.workers) == (7, "httpx", 2)
    assert [s.family for s in started["sockets"]] == [2, 1]   # AF_INET (the SDK's), then AF_UNIX (the control socket)
    for s in started["sockets"]:
        s.close()


def test_a_killed_supervisor_takes_its_workers_with_it(tmp_path):
    """Catches workers left serving unsupervised after the parent is SIGKILLed (no parent-death signal)."""
    proc, port, sock, log = _start(tmp_path, _env(tmp_path))
    try:
        _wait(proc, lambda: len(_workers(proc.pid)) == 2 and _serving(log, _workers(proc.pid)), log)
        workers = _workers(proc.pid)
        proc.kill()
        proc.wait(timeout=10)
        deadline = time.monotonic() + 10
        while any(_running(w) for w in workers) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert [w for w in workers if _running(w)] == [], log.read_text()[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()
