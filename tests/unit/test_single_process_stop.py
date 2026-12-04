"""SIGTERM to `python -m training` (gateway and engine in one process) stops the engine first: it unregisters
through the gateway's control listener while that still answers, and the process exits 0."""
import os
import signal
import subprocess
import sys
import time

import httpx

from .test_rotate_readiness_marker import REPO, _free_port


def test_sigterm_unregisters_the_engine_before_the_gateway_stops(tmp_path):
    """Catches a signal taken by one of uvicorn's servers instead of ours: the gateway stops first, the engine's
    unregister finds no listener ("Unregistering fake failed"), or the process ends before its cleanup."""
    port = _free_port()
    env = {**os.environ, "PYTHONPATH": str(REPO), "METADATA_DIR": str(tmp_path / "meta"),
           "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "ckpt"), "TINKER_API_KEY": "k", "SESSION_TIMEOUT_S": "-1",
           "RAY_DISABLE_AUTO_INIT": "1", "NUM_GPUS": "1"}
    log = tmp_path / "server.log"
    proc = subprocess.Popen([sys.executable, "-m", "training", "--backend", "fake", "--host", "127.0.0.1",
                             "--port", str(port)], cwd=str(REPO), env=env, stdout=open(log, "w"),
                            stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 60
        while "Registered with the gateway as fake" not in log.read_text():
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()[-3000:]
            time.sleep(0.2)
        assert httpx.get(f"http://127.0.0.1:{port}/health", headers={"X-API-Key": "k"}, timeout=5).status_code == 200
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0, log.read_text()[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()
    text = log.read_text()
    assert "Engine fake unregistered" in text and "Unregistering fake failed" not in text, text[-3000:]
