"""Two engine processes behind one gateway process, sharing one METADATA_DIR: models land on the engine the table
gives their base model; a killed engine's models are 404 within 1 s; it registers again on a fresh socket and
serves a create within 10 s, /health naming it DOWN between; the other engine's forward_backward, held in flight
through all of it, then completes. A table the gateway cannot route by stops it at start."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[3]
KEY = "k"
TABLE = [{"name": "a", "backend": "fake", "base_models": ["fake/a"]},
         {"name": "b", "backend": "fake", "base_models": ["fake/b"]}]


def _env(tmp: Path, **extra: str) -> dict:
    return {**os.environ, "PYTHONPATH": str(REPO), "METADATA_DIR": str(tmp / "meta"),
            "TINKERCLOUD_CHECKPOINT_BASE": str(tmp / "ckpt"), "TINKER_API_KEY": KEY, "SESSION_TIMEOUT_S": "-1",
            "RAY_DISABLE_AUTO_INIT": "1", "NUM_GPUS": "1", "TINKERCLOUD_ENGINES": json.dumps(TABLE),
            "FAKE_BACKEND_GATE": str(tmp / "gate"), **extra}


def _engine(tmp: Path, name: str, log: str) -> subprocess.Popen:
    models = json.dumps([{"model_name": f"fake/{name}", "max_context_length": 512}])
    return subprocess.Popen([sys.executable, "-m", "training.engine", "--name", name, "--backend", "fake",
                             "--socket-dir", str(tmp / "socks"), "--control-socket", str(tmp / "gw.sock"),
                             "--heartbeat-interval", "1"],
                            cwd=str(REPO), env=_env(tmp, SUPPORTED_MODELS=models, FAKE_BACKEND_TRACE=str(tmp / f"{name}.trace")),
                            stdout=open(tmp / log, "w"), stderr=subprocess.STDOUT)


def _fresh(port: int, method: str, path: str, **kw) -> httpx.Response:
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-API-Key": KEY}, timeout=30) as c:
        return c.request(method, path, **kw)


def _states(port: int) -> dict:
    return {e["name"]: e["state"] for e in _fresh(port, "GET", "/health").json()["engines"]}


def _until(ok, timeout: float, what: str, logs) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            if ok():
                return time.monotonic() - t0
        except (httpx.TransportError, OSError, KeyError, ValueError):
            pass
        time.sleep(0.05)
    raise AssertionError(f"{what} not within {timeout}s: " + "".join(Path(p).read_text()[-2000:] for p in logs))


def _created(port: int, sid: str, seq: int, base_model: str) -> str:
    r = _fresh(port, "POST", "/api/v1/create_model", json={"session_id": sid, "model_seq_id": seq, "base_model": base_model,
                                                          "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}})
    assert r.status_code == 200, r.text
    _result(port, r.json()["request_id"])
    return r.json()["model_id"]


def _result(port: int, request_id: str) -> dict:
    r = _fresh(port, "POST", f"/api/v1/retrieve_future/{request_id}", json={"request_id": request_id})
    assert r.status_code == 200, r.text
    return r.json()


def _ops(trace: Path) -> list:
    return [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []


FB = {"forward_backward_input": {"data": [{"model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]},
                                           "loss_fn_inputs": {"target_tokens": {"data": [2, 3, 4], "dtype": "int64", "shape": [3]},
                                                              "weights": {"data": [1.0, 1.0, 1.0], "dtype": "float32", "shape": [3]}}}],
                                 "loss_fn": "cross_entropy"}, "seq_id": 1}


def test_a_killed_engine_takes_only_its_own_models_and_comes_back(tmp_path):
    (tmp_path / "gate").mkdir()
    (tmp_path / "socks").mkdir()
    port = _free_port()
    logs = [tmp_path / n for n in ("gateway.log", "a.log", "b.log", "b2.log")]
    for p in logs:
        p.touch()
    gateway = subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(port),
                                "--control-socket", str(tmp_path / "gw.sock"), "--workers", "2"],
                               cwd=str(REPO), env=_env(tmp_path), stdout=open(logs[0], "w"), stderr=subprocess.STDOUT)
    procs = [gateway]
    try:
        _until(lambda: (tmp_path / "gw.sock").exists(), 60, "gateway up", logs)
        a, b = _engine(tmp_path, "a", "a.log"), _engine(tmp_path, "b", "b.log")
        procs += [a, b]
        _until(lambda: _states(port) == {"a": "UP", "b": "UP"}, 60, "both engines UP", logs)
        time.sleep(1.0)   # every worker's registry refresh has run

        caps = _fresh(port, "GET", "/api/v1/get_server_capabilities").json()
        assert sorted(m["model_name"] for m in caps["supported_models"]) == ["fake/a", "fake/b"], caps
        assert _fresh(port, "GET", "/api/v1/training_runs").status_code == 501   # no list missing an engine
        assert _fresh(port, "GET", "/api/v1/healthz").status_code == 200          # a route no engine owns

        sid = _fresh(port, "POST", "/api/v1/create_session", json={"tags": [], "user_metadata": {}, "sdk_version": "t"}).json()["session_id"]
        ma, mb = _created(port, sid, 0, "fake/a"), _created(port, sid, 1, "fake/b")
        assert ma.startswith("model_a_") and mb.startswith("model_b_"), (ma, mb)
        assert [o["model_id"] for o in _ops(tmp_path / "a.trace") if o["op"] == "create_model"] == [ma]
        assert [o["model_id"] for o in _ops(tmp_path / "b.trace") if o["op"] == "create_model"] == [mb]
        r = _fresh(port, "POST", "/api/v1/create_model", json={"session_id": sid, "model_seq_id": 2, "base_model": "fake/c",
                                                              "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}})
        assert r.status_code == 400 and "fake/c" in r.json()["error"], r.text

        hold = tmp_path / "gate" / f"{ma}.fb.hold"
        hold.touch()
        fb = _fresh(port, "POST", "/api/v1/forward_backward", json={**FB, "model_id": ma})
        assert fb.status_code == 200, fb.text
        a_pid = a.pid

        b.send_signal(signal.SIGKILL)
        b.wait(timeout=10)
        killed = time.monotonic()
        took = _until(lambda: _fresh(port, "POST", "/api/v1/forward_backward", json={**FB, "model_id": mb}).status_code == 404,
                      1.0, "B's model 404", logs)
        assert time.monotonic() - killed < 1.0, took
        assert _states(port) == {"a": "UP", "b": "DOWN"}
        r = _fresh(port, "POST", "/api/v1/create_model", json={"session_id": sid, "model_seq_id": 3, "base_model": "fake/b",
                                                              "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}})
        assert r.status_code == 503, r.text   # B's base model while B is DOWN: retryable

        b2 = _engine(tmp_path, "b", "b2.log")
        procs.append(b2)
        restarted = time.monotonic()
        _until(lambda: _states(port) == {"a": "UP", "b": "UP"}, 10, "B UP again", logs)
        mb2 = _created(port, sid, 4, "fake/b")
        assert time.monotonic() - restarted < 10.0
        assert mb2.startswith("model_b_")
        r = _fresh(port, "POST", "/api/v1/forward_backward", json={**FB, "model_id": mb})
        assert r.status_code == 404, r.text   # the new B does not know the old B's model

        # B's start ran its purge and sweeps: on its own directory, so A's held future is still there
        hold.unlink()
        assert "loss" in _result(port, fb.json()["request_id"])
        assert a.poll() is None and a.pid == a_pid   # A was never restarted
        assert sorted(p.name for p in (tmp_path / "meta" / "engines").iterdir()) == ["a", "b"]
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


BAD_TABLES = [
    ("names repeat", [{"name": "a", "backend": "fake", "base_models": ["x"]}, {"name": "a", "backend": "fake", "base_models": ["y"]}],
     "engine names repeat"),
    ("a GPU on two engines", [{"name": "a", "backend": "fake", "gpus": [0, 1], "base_models": ["x"]},
                              {"name": "b", "backend": "fake", "gpus": [1], "base_models": ["y"]}], "a GPU is given to two engines"),
    ("a base model on two engines", [{"name": "a", "backend": "fake", "base_models": ["x"]},
                                     {"name": "b", "backend": "fake", "base_models": ["x"]}], "base model 'x' is on"),
    ("an engine of two with no base_models", [{"name": "a", "backend": "fake", "base_models": ["x"]},
                                              {"name": "b", "backend": "fake"}], "each names its base_models"),
    ("an engine of two with empty base_models", [{"name": "a", "backend": "fake", "base_models": ["x"]},
                                                 {"name": "b", "backend": "fake", "base_models": []}],
     "base_models lists no model"),
    ("one engine with empty base_models", [{"name": "a", "backend": "fake", "base_models": []}],
     "base_models lists no model"),
    ("an unknown backend", [{"name": "a", "backend": "nope"}], "engine backend 'nope'"),
    ("a non-ASCII name", [{"name": "é1", "backend": "fake"}], "engine name 'é1'"),
    ("a dash in a name", [{"name": "a-b", "backend": "fake"}], "engine name 'a-b'"),
    ("not JSON", "[{name: a}]", "TINKERCLOUD_ENGINES is not JSON"),
]


def test_a_table_the_gateway_cannot_route_by_stops_it_at_start(tmp_path):
    """Catches a table accepted that sends two engines one GPU or one base model, or a name that cannot live in
    an id (the gateway parses ids back with [a-z0-9_])."""
    for case, table, message in BAD_TABLES:
        r = subprocess.run([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(_free_port()),
                            "--control-socket", str(tmp_path / "gw.sock")], cwd=str(REPO),
                           env=_env(tmp_path, TINKERCLOUD_ENGINES=table if isinstance(table, str) else json.dumps(table)), capture_output=True, text=True,
                           timeout=120)
        assert r.returncode != 0 and message in r.stderr, (case, r.returncode, r.stderr[-2000:])


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
