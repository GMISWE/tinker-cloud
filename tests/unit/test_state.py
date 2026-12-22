"""No server process starts without the state server: each entry point exits 1, names itself and the setting, and
leaves nothing behind."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ENTRY_POINTS = {
    "training": ["training", "--backend", "fake", "--host", "127.0.0.1", "--port", "0"],
    "engine t": ["training.engine", "--name", "t", "--backend", "fake"],
    "gateway": ["training.gateway", "--host", "127.0.0.1", "--port", "0", "--workers", "2"],
}


@pytest.mark.parametrize("url", [None, "redis://:hunter2@127.0.0.1:1", "hunter2"])
@pytest.mark.parametrize("process", ENTRY_POINTS)
def test_an_entry_point_refuses_to_start_without_the_state_server(process, url, tmp_path):
    """Catches an entry point that starts anyway, and fails at the first request that needs the state; one that
    refuses only after it has moved files in METADATA_DIR; and a message that puts the URL's password in the log."""
    env = {**os.environ, "PYTHONPATH": str(REPO), "METADATA_DIR": str(tmp_path / "meta"),
           "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "ckpt"), "TINKERCLOUD_CONTROL_SOCKET": str(tmp_path / "c.sock"),
           "TINKER_API_KEY": "k"}
    env.pop("TINKERCLOUD_STATE_URL")
    if url is not None:
        env["TINKERCLOUD_STATE_URL"] = url
    module, *args = ENTRY_POINTS[process]
    r = subprocess.run([sys.executable, "-m", module, *args], cwd=str(REPO), env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1, r.stderr[-2000:]
    last = r.stderr.strip().splitlines()[-1]
    assert last.startswith(f"{process}: ") and "TINKERCLOUD_STATE_URL" in last, r.stderr[-2000:]
    assert "hunter2" not in r.stderr
    assert list(tmp_path.iterdir()) == []
