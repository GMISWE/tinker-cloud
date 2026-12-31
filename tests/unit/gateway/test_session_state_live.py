"""Real processes: gateways and an engine on one state server, killed under a session."""
import asyncio
import os
import signal
import subprocess
import sys
import time

from tinkercloud_state_client import StateClient

from .test_two_engines import REPO, _created, _engine, _env, _free_port, _fresh, _result, _states, _until

PROMPT = {"prompt": {"tokens": [1, 2, 3]}, "num_samples": 1, "sampling_params": {"max_tokens": 2}}


def _server_pid(url):
    async def ask():
        return (await StateClient(url).execute_command(b"INFO", b"server")).decode()
    return int(asyncio.run(ask()).split("process_id:")[1].split()[0])


def test_a_session_outlives_its_gateway_and_its_state_server_and_ends_with_its_heartbeats(tmp_path, own_state_server, monkeypatch):
    url, _stop, start = own_state_server
    monkeypatch.setenv("TINKERCLOUD_STATE_URL", url)
    (tmp_path / "gate").mkdir()
    (tmp_path / "socks").mkdir()
    port = _free_port()
    logs = [tmp_path / n for n in ("g1.log", "a.log", "g2.log")]
    for p in logs:
        p.touch()

    def gateway(log):
        return subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(port),
                                 "--control-socket", str(tmp_path / "gw.sock"), "--workers", "2"], cwd=str(REPO),
                                env=_env(tmp_path, SESSION_TIMEOUT_S="26", SESSION_REAP_INTERVAL_S="0.5"),
                                stdout=open(log, "w"), stderr=subprocess.STDOUT)

    def beat():
        return _fresh(port, "POST", "/api/v1/session_heartbeat", json={"session_id": sid}).status_code

    def live_models():
        return _fresh(port, "GET", "/health").json()["model_ids"]

    def check(clients):
        assert beat() == 200
        session = _fresh(port, "GET", f"/api/v1/sessions/{sid}").json()
        assert session["training_run_ids"] == [model] and session["sampler_ids"] == [sampler], session
        for seq in range(4):
            r = _fresh(port, "POST", "/api/v1/asample", json={**PROMPT, "sampling_session_id": sampler, "seq_id": 100 * clients + seq})
            assert r.status_code == 200, r.text
        joined = _fresh(port, "POST", "/api/v1/join_sampling_session", json={"sampling_session_id": sampler})
        assert joined.json()["client_counter"] == clients and live_models() == [model]
    procs = [gateway(logs[0])]
    try:
        _until((tmp_path / "gw.sock").exists, 60, "gateway up", logs)
        procs.append(_engine(tmp_path, "a", "a.log"))
        _until(lambda: _states(port) == {"a": "UP"}, 60, "a UP", logs)
        time.sleep(1.0)
        sid = _fresh(port, "POST", "/api/v1/create_session", json={"tags": [], "user_metadata": {}, "sdk_version": "t"}).json()["session_id"]
        model = _created(port, sid, 0, "fake/a")
        saved = _fresh(port, "POST", "/api/v1/save_weights_for_sampler", json={"model_id": model, "seq_id": 1, "sampling_session_seq_id": 0})
        sampler = _result(port, saved.json()["request_id"])["sampling_session_id"]
        check(1)
        procs[0].send_signal(signal.SIGKILL)
        procs[0].wait(timeout=10)
        time.sleep(1.5)
        procs.append(gateway(logs[2]))
        _until(lambda: _states(port) == {"a": "UP"}, 30, "gateway again", logs)
        check(2)
        time.sleep(1.5)   # past the second an `everysec` log may lose
        os.kill(_server_pid(url), signal.SIGKILL)
        _until(lambda: beat() == 503, 5, "the state server gone", logs)
        time.sleep(27)   # longer than the session timeout
        start()
        _until(lambda: _fresh(port, "GET", f"/api/v1/sessions/{sid}").status_code == 200, 5, "the session again", logs)
        time.sleep(2)   # reaper passes before the first heartbeat
        check(3)
        _until(lambda: live_models() == [], 40, "the silent session's model gone", logs)
        assert _fresh(port, "GET", f"/api/v1/sessions/{sid}").status_code == 404
        for _ in range(10):
            assert _fresh(port, "GET", f"/api/v1/samplers/{sampler}").status_code == 404
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_two_gateways_serve_one_session_and_one_goes_on_alone(tmp_path, own_state_server, monkeypatch):
    """Catches state that one gateway keeps to itself: what is made through one is unknown to the other, or goes with it."""
    url, _stop, _start = own_state_server
    monkeypatch.setenv("TINKERCLOUD_STATE_URL", url)
    (tmp_path / "gate").mkdir()
    (tmp_path / "socks").mkdir()
    ports = [_free_port(), _free_port()]
    logs = [tmp_path / n for n in ("g0.log", "g1.log", "a.log")]
    procs = []

    def post(i, path, **body):
        r = _fresh(ports[i], "POST", f"/api/v1/{path}", json=body)
        assert r.status_code == 200, r.text
        return r.json()

    def session(i):
        doc = _fresh(ports[i], "GET", f"/api/v1/sessions/{sid}").json()
        return doc["training_run_ids"], doc["sampler_ids"]
    try:
        for i, socket in enumerate(("gw.sock", "other.sock")):   # the engine registers with the first
            procs.append(subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(ports[i]),
                                           "--control-socket", str(tmp_path / socket)], cwd=str(REPO),
                                          env=_env(tmp_path, SESSION_TIMEOUT_S="600", SESSION_REAP_INTERVAL_S="0.5"),
                                          stdout=open(logs[i], "w"), stderr=subprocess.STDOUT))
            _until((tmp_path / socket).exists, 60, f"gateway {i} up", logs[:i + 1])
        procs.append(_engine(tmp_path, "a", "a.log"))
        for port in ports:
            _until(lambda: _states(port) == {"a": "UP"}, 60, "a UP", logs)
        sid = post(0, "create_session", tags=[], user_metadata={}, sdk_version="t")["session_id"]
        model = _created(ports[1], sid, 0, "fake/a")
        saved = post(0, "save_weights_for_sampler", model_id=model, seq_id=1, sampling_session_seq_id=0)
        sampler = _result(ports[1], saved["request_id"])["sampling_session_id"]
        assert session(0) == session(1) == ([model], [sampler])
        joined = [post(i % 2, "join_sampling_session", sampling_session_id=sampler)["client_counter"] for i in range(4)]
        assert joined == [1, 2, 3, 4]
        procs[1].kill()
        procs[1].wait()
        post(0, "session_heartbeat", session_id=sid)
        post(0, "asample", **PROMPT, sampling_session_id=sampler, seq_id=0)
        again = _created(ports[0], sid, 1, "fake/a")
        assert session(0) == ([model, again], [sampler])
        time.sleep(2)   # reaper passes of the gateway that is left
        assert sorted(_fresh(ports[0], "GET", "/health").json()["model_ids"]) == sorted([model, again])
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
