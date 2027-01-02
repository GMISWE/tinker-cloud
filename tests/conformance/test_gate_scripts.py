"""The gates of scripts/gates that run on any backend, as processes against a live server: the exit status and the
printed verdict agree. tests/fakes/run_gate.py makes the wrong answers and lists the doubles."""
import json
import os
import subprocess
import sys

import pytest

from .conftest import API_KEY, REPO_ROOT, Server

G2, G2_PIPELINED = ("g2_client_order.py", "G2 order:"), ("g2_pipelined.py", "PIPELINED:")
HF_PARITY = ("g_lp_hf_parity.py", "G_lp HF-parity (E1, bf16 tolerance):")
OVERLAP = ("g8e_overlap_check.py", "G8e overlap:")


@pytest.fixture(scope="module")
def gate_server(tmp_path_factory):   # one topology: a gate reads only the answers
    srv = Server(tmp_path_factory.mktemp("gate_scripts"))
    try:
        srv.wait_healthy()
        yield srv
    finally:
        srv.stop()


def run_gate(server, tmp_path, fault, script, *args):
    run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tests/fakes/run_gate.py"), fault, str(tmp_path),
         str(REPO_ROOT / "scripts/gates" / script), *args],
        timeout=180, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "TINKER_BASE_URL": server.base_url, "TINKER_API_KEY": API_KEY})
    print(run.stdout)
    return run


@pytest.mark.parametrize("gate, fault", [
    # a PASS exits 0: catches a gate that always exits 1
    (G2, "none"), (G2_PIPELINED, "none"), (HF_PARITY, "none"), (OVERLAP, "none"),
    # a FAIL exits 1: catches a gate that prints it and exits 0
    (G2, "short-logprobs"), (G2_PIPELINED, "short-logprobs"), (HF_PARITY, "hf-one-token-off"), (OVERLAP, "short-logprobs"),
    # G2 needs one output per datum: this catches a check that refuses only extra outputs
    (G2, "last-output-missing"), (G2_PIPELINED, "last-output-missing"),
    # and this one a check that refuses only missing outputs
    (G2, "last-output-twice"), (G2_PIPELINED, "last-output-twice"),
], ids=lambda v: v if isinstance(v, str) else v[0].removesuffix(".py"))
def test_a_gate_exits_with_its_verdict(gate_server, tmp_path, gate, fault):
    script, label = gate
    run = run_gate(gate_server, tmp_path, fault, script)
    verdict, status = ("PASS", 0) if fault == "none" else ("FAIL", 1)
    assert f"{label} {verdict}" in run.stdout
    assert run.returncode == status


@pytest.mark.parametrize("fault, all_ok, status", [
    ("none", True, 0),              # catches a gate that always exits 1
    ("no-end-of-text", False, 1),   # catches a gate that prints ALL_OK=False and exits 0
])
def test_the_sampling_contract_gate_exits_with_its_verdict(gate_server, tmp_path, fault, all_ok, status):
    model = tmp_path / "model"   # a directory, for a context length above the gate's max_tokens of 8192
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
                                                   "max_position_embeddings": 16384}))
    out = tmp_path / "gate.json"
    run = run_gate(gate_server, tmp_path, fault, "g_sampling_contract.py", "--base-model", str(model), "--out", str(out))
    result = json.loads(out.read_text())
    assert result["ran_to_the_end"] and result["all_ok"] is all_ok
    assert run.returncode == status
