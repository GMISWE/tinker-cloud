"""The workers scripts/lib/nemo_rl_env.sh installs environments for are the ones NeMo RL starts for this backend.
A worker missing from the script's list shows only as a first create_model that installs for minutes."""

import importlib.util
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[4] / "scripts" / "lib" / "nemo_rl_env.sh"
WORKER = re.compile(r"nemo_rl\.models\.[a-z_.]+\.[A-Z]\w*Worker\b")


def test_every_worker_the_policy_and_the_generation_start_is_installed():
    spec = importlib.util.find_spec("nemo_rl")
    if spec is None:
        pytest.skip("needs the NeMo RL image")
    models = Path(spec.origin).parent / "models"
    started = {
        name
        for source in ("policy/lm_policy.py", "generation/vllm/vllm_generation.py")
        for name in WORKER.findall((models / source).read_text())
    }
    listed = re.search(r"^workers=\((.*?)^\)", SCRIPT.read_text(), re.M | re.S)
    assert listed is not None
    assert set(WORKER.findall(listed.group(1))) == started
