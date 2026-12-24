"""Real processes: an engine, the gateway it registered with, and another one that goes on when the first is killed."""
import subprocess
import sys
import time

from .test_two_engines import REPO, _created, _engine, _env, _free_port, _fresh, _result, _states, _until

PROMPT = {"prompt": {"tokens": [1, 2, 3]}, "num_samples": 1, "sampling_params": {"max_tokens": 2}}


def test_an_engine_needs_no_gateway_of_its_own_for_a_sampler_or_a_failed_create(tmp_path, own_state_server, monkeypatch):
    """Catches a save that fails, and a failed create whose row stays, while the gateway the engine registered with is dead."""
    url, _stop, _start = own_state_server
    monkeypatch.setenv("TINKERCLOUD_STATE_URL", url)
    (tmp_path / "gate").mkdir()
    (tmp_path / "socks").mkdir()
    ports = [_free_port(), _free_port()]
    logs = [tmp_path / n for n in ("g0.log", "g1.log", "a.log")]
    procs = []

    def post(route, **body):
        r = _fresh(ports[1], "POST", f"/api/v1/{route}", json=body)
        assert r.status_code == 200, r.text
        return r.json()
    try:
        for i, socket in enumerate(("gw.sock", "other.sock")):   # the engine registers with the first
            procs.append(subprocess.Popen([sys.executable, "-m", "training.gateway", "--host", "127.0.0.1", "--port", str(ports[i]),
                                           "--control-socket", str(tmp_path / socket)], cwd=str(REPO),
                                          env=_env(tmp_path, SESSION_TIMEOUT_S="600"),
                                          stdout=open(logs[i], "w"), stderr=subprocess.STDOUT))
            _until((tmp_path / socket).exists, 60, f"gateway {i} up", logs[:i + 1])
        procs.append(_engine(tmp_path, "a", "a.log"))
        _until(lambda: _states(ports[1]) == {"a": "UP"}, 60, "a UP", logs)
        sid = post("create_session", tags=[], user_metadata={}, sdk_version="t")["session_id"]
        model = _created(ports[1], sid, 0, "fake/a")
        procs[0].kill()
        procs[0].wait()
        began = time.monotonic()
        saved = post("save_weights_for_sampler", model_id=model, seq_id=1, sampling_session_seq_id=0)
        sampler = _result(ports[1], saved["request_id"])["sampling_session_id"]
        assert time.monotonic() - began < 5
        assert _fresh(ports[1], "GET", f"/api/v1/sessions/{sid}").json()["sampler_ids"] == [sampler]
        post("asample", **PROMPT, sampling_session_id=sampler, seq_id=0)

        path = _result(ports[1], post("save_weights", model_id=model, seq_id=2, path="c")["request_id"])["path"]
        (tmp_path / "gate" / f"{sid}:train:1.fail").touch()
        began = time.monotonic()
        load = post("load_weights", session_id=sid, model_seq_id=1, path=path, optimizer=False)
        r = _fresh(ports[1], "POST", "/api/v1/retrieve_future", json={"request_id": load["request_id"]})
        assert r.status_code == 400 and "failed by" in r.text, r.text
        assert time.monotonic() - began < 5
        assert _fresh(ports[1], "GET", f"/api/v1/sessions/{sid}").json()["training_run_ids"] == [model]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
