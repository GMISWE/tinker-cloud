"""Real processes: two engines behind a gateway of two workers, and the state server they share."""
import signal
import subprocess
import sys
import time

from .test_two_engines import REPO, _created, _engine, _env, _free_port, _fresh, _result, _states, _until


def _save(port, model, name, seq, **kw):
    return _fresh(port, "POST", "/api/v1/save_weights", json={"model_id": model, "seq_id": seq, "path": name, "overwrite": True, **kw})


def test_records_outlive_a_killed_engine_and_a_restarted_state_server(tmp_path, own_state_server, monkeypatch):
    url, stop, start = own_state_server
    monkeypatch.setenv("TINKERCLOUD_STATE_URL", url)
    monkeypatch.setenv("FAKE_BACKEND_SAVE_DELAY_S", "3")
    (tmp_path / "gate").mkdir()
    (tmp_path / "socks").mkdir()
    port = _free_port()
    logs = [tmp_path / n for n in ("gateway.log", "a.log", "b.log", "b2.log")]
    for p in logs:
        p.touch()
    procs = [subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(port),
                               "--control-socket", str(tmp_path / "gw.sock"), "--workers", "2"],
                              cwd=str(REPO), env=_env(tmp_path), stdout=open(logs[0], "w"), stderr=subprocess.STDOUT)]

    def listed():
        r = _fresh(port, "GET", "/api/v1/checkpoints")
        assert r.status_code == 200, r.text
        return {c["tinker_path"].split("/", 3)[3]: c["status"] for c in r.json()["checkpoints"]}
    try:
        _until((tmp_path / "gw.sock").exists, 60, "gateway up", logs)
        a, b = _engine(tmp_path, "a", "a.log"), _engine(tmp_path, "b", "b.log")
        procs += [a, b]
        _until(lambda: _states(port) == {"a": "UP", "b": "UP"}, 60, "both UP", logs)
        time.sleep(1.0)
        sid = _fresh(port, "POST", "/api/v1/create_session", json={"tags": [], "user_metadata": {}, "sdk_version": "t"}).json()["session_id"]
        ma, mb = _created(port, sid, 0, "fake/a"), _created(port, sid, 1, "fake/b")
        for m in (ma, mb):
            _result(port, _save(port, m, "slow-w", 1).json()["request_id"])
        assert listed() == {"weights/slow-w": "completed"} and len(_fresh(port, "GET", "/api/v1/checkpoints").json()["checkpoints"]) == 2
        assert _save(port, mb, "slow-w", 2).status_code == 200           # killed in the middle of it
        assert _save(port, mb, "slow-w2", 3).status_code == 200
        _until(lambda: "pending" in {c["status"] for c in _fresh(port, "GET", f"/api/v1/training_runs/{mb}/checkpoints").json()["checkpoints"]},
               2, "the overwrite pending", logs)
        b.send_signal(signal.SIGKILL)
        b.wait(timeout=10)
        _until(lambda: _states(port)["b"] == "DOWN", 5, "b DOWN", logs)
        path = f"/api/v1/training_runs/{mb}/checkpoints/weights/slow-w"
        assert len(_fresh(port, "GET", "/api/v1/training_runs").json()["training_runs"]) == 2
        assert _fresh(port, "DELETE", path).status_code == 503
        procs.append(_engine(tmp_path, "b", "b2.log"))
        _until(lambda: _states(port)["b"] == "UP", 30, "b UP again", logs)
        rows = _fresh(port, "GET", f"/api/v1/training_runs/{mb}/checkpoints").json()["checkpoints"]
        assert [(c["checkpoint_id"], c["status"]) for c in rows] == [("weights/slow-w", "completed")], rows

        # an id whose run is recorded, and whose model is gone from its engine, is refused by the other engine too
        load = {"session_id": sid, "model_seq_id": 7, "optimizer": False}
        made = _fresh(port, "POST", "/api/v1/load_weights", json={**load, "path": f"tinker://{ma}/weights/slow-w"})
        _result(port, made.json()["request_id"])
        unloaded = _fresh(port, "POST", "/api/v1/unload_model", json={"model_id": f"{sid}:train:7"})
        assert unloaded.status_code == 200, unloaded.text
        _result(port, unloaded.json()["request_id"])
        _until(lambda: f"{sid}:train:7" not in _fresh(port, "GET", f"/api/v1/sessions/{sid}").text, 10, "the model gone", logs)
        reused = _fresh(port, "POST", "/api/v1/load_weights", json={**load, "path": f"tinker://{mb}/weights/slow-w"})
        assert reused.status_code == 400 and "after it was created" in reused.text, reused.text

        # the state server goes and comes back under the running servers, during a save
        assert _save(port, ma, "slow-w", 2).status_code == 200
        time.sleep(1)
        stop()
        assert _fresh(port, "GET", "/api/v1/training_runs").status_code == 503
        assert _fresh(port, "GET", "/api/v1/healthz").status_code == 200
        time.sleep(3)
        start()
        _until(lambda: _fresh(port, "GET", "/api/v1/training_runs").status_code == 200, 5, "reads again", logs)
        _until(lambda: {c["status"] for c in _fresh(port, "GET", f"/api/v1/training_runs/{ma}/checkpoints").json()["checkpoints"]}
                         == {"completed"}, 15, "the interrupted save settled", logs)
        _result(port, _save(port, ma, "slow-w", 4).json()["request_id"])
        assert _fresh(port, "DELETE", path).status_code == 204 and _fresh(port, "GET", f"/api/v1/training_runs/{mb}/checkpoints").json()["checkpoints"] == []
        kept = tmp_path / "ckpt" / mb / "saves"
        _until(lambda: list(kept.iterdir()) == [], 20, "bytes removed", logs)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
