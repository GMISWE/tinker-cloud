"""`python -m training.gateway --workers 2` under its spawn supervisor: a killed worker is replaced and
the listeners keep answering; SIGTERM stops every worker; Ctrl-C to the process group drains an open request; a fault every worker would hit at start stops the
parent before it spawns; a killed parent takes its workers with it; the workers run on the parent's
configuration, CLI overrides included."""
import os
import pickle
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from training import config as config_module
from training.gateway import __main__ as gateway_main

from .test_workers import KEY, REPO, _env, _free_port, _fresh, _wait


def test_a_worker_dies_when_its_parent_dies(tmp_path):
    """A SIGKILLed supervisor must not leave a worker serving. Linux asks the kernel (prctl). macOS watches
    the parent with NOTE_EXIT, because it has no PR_SET_PDEATHSIG."""
    child = tmp_path / "child.py"
    child.write_text(
        "import sys, time\n"
        "from training.gateway.serve import _die_with_parent\n"
        "_die_with_parent(int(sys.argv[1]))\n"
        "print('armed', flush=True)\n"
        "time.sleep(30)\n"
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import os, subprocess, sys\n"
        "env = os.environ.copy()\n"
        "env['PYTHONPATH'] = sys.argv[2]\n"
        "child = subprocess.Popen([sys.executable, sys.argv[1], str(os.getpid())], env=env, stdout=subprocess.PIPE, text=True)\n"
        "line = child.stdout.readline()\n"
        "assert line.strip() == 'armed', line\n"
        "print(child.pid, flush=True)\n"
        "os._exit(0)\n"
    )
    proc = subprocess.Popen([sys.executable, str(parent), str(child), str(REPO)], stdout=subprocess.PIPE, text=True)
    pid = None
    try:
        line = proc.stdout.readline()
        pid = int(line.strip())
        assert proc.wait(timeout=10) == 0
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        raise AssertionError(f"worker {pid} still alive after its parent died")
    finally:
        if proc.poll() is None:
            proc.kill()
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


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
                            cwd=str(REPO), env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            start_new_session=True)   # its own process group, as a terminal gives a command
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
        _wait(proc, lambda: all(_fresh(port, "GET", "/health").status_code == 200 for _ in range(10))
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


def _read_request(conn: socket.socket) -> None:
    data = b""
    while b"\r\n\r\n" not in data:
        data += conn.recv(65536)
    head, body = data.split(b"\r\n\r\n", 1)
    headers = head.lower()
    if b"transfer-encoding: chunked" in headers:
        while not body.endswith(b"0\r\n\r\n"):
            body += conn.recv(65536)
    elif b"content-length:" in headers:
        length = int(headers.split(b"content-length:")[1].split(b"\r\n")[0])
        while len(body) < length:
            body += conn.recv(65536)


def test_ctrl_c_to_the_process_group_drains_an_open_request(tmp_path):
    """Catches the supervisor's stop sent as a signal: Ctrl-C reaches every worker in the terminal's process
    group, and a SIGTERM relayed after it is a second signal, which forces and drops the open request."""
    engine_sock = tmp_path / "e.sock"
    slow, arrived = threading.Event(), threading.Event()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(engine_sock))
    listener.listen(64)

    def answer(conn: socket.socket) -> None:
        with conn:
            _read_request(conn)
            if slow.is_set():
                arrived.set()
                time.sleep(2)
            conn.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n"
                         b"connection: close\r\n\r\n{}")

    def engine() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:   # the listener closed at the test's end
                return
            threading.Thread(target=answer, args=(conn,), daemon=True).start()
    threading.Thread(target=engine, daemon=True).start()
    proc, port, sock, log = _start(tmp_path, _env(tmp_path))
    cleanup = {"json": {"request_ids": ["req_fake_0123456789abcdef"]}}
    try:
        _wait(proc, lambda: len(_workers(proc.pid)) == 2 and _serving(log, _workers(proc.pid)), log)
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(sock)), base_url="http://gateway", timeout=5,
                          headers={"X-API-Key": KEY}) as control:
            r = control.post("/engines/register", json={"name": "fake", "backend": "fake", "gpus": None,
                                                         "socket": str(engine_sock), "pid": os.getpid(),
                                                         "base_model_sampling": False, "supported_models": []})
            assert r.status_code == 200, r.text
        _wait(proc, lambda: all(_fresh(port, "POST", "/api/v1/cleanup_futures", **cleanup).status_code == 200
                                for _ in range(10)), log)   # both workers route to the engine
        slow.set()
        answered = []
        request = threading.Thread(target=lambda: answered.append(
            _fresh(port, "POST", "/api/v1/cleanup_futures", **cleanup).status_code))
        request.start()
        assert arrived.wait(10)
        os.killpg(proc.pid, signal.SIGINT)
        request.join(15)
        assert answered == [200], log.read_text()[-3000:]
        assert proc.wait(timeout=10) == 0, log.read_text()[-3000:]
        # uvicorn logs this only while it drains open connections; a forced server skips the wait, and the
        # request above may still finish while the gateway closes (read 2026-12-03: 200 after a forced stop)
        assert "Waiting for connections to close" in log.read_text(), log.read_text()[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()
        listener.close()
