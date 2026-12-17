"""AutomodelWorker.load_state on a single CPU rank, with real checkpoint readers."""
import sys
from runpy import run_module
from unittest.mock import Mock

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

from tinkercloud.training.backends.automodel import adapter as am
from tinkercloud.training.backends.automodel.errors import StateMismatch
from tinkercloud.training.backends.automodel.lora import LoraSpec
from tinkercloud.training.checkpoints.interchange import ADAPTER_WEIGHTS_FILE, HF_ADAPTER_DIRNAME


@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    # Only setup and training need these imports. Execute worker.py without caching a stubbed worker module.
    for name in ("dion", "nemo_automodel", "nemo_automodel.components._peft.lora",
                 "nemo_automodel.components.distributed.config", "nemo_automodel.components.distributed.mesh",
                 "nemo_automodel.components.training.utils", "tinkercloud.training.backends.automodel.peft"):
        monkeypatch.setitem(sys.modules, name, Mock())
    cls = run_module("tinkercloud.training.backends.automodel.worker")["AutomodelWorker"]
    lora = LoraSpec(rank=2, alpha=2, target_modules=("q_proj",), dropout=0.0, optimizer="adamw")
    worker = cls(rank=0, base_model="base", lora=lora, config=None)
    worker.live = "t"
    worker.tenant_lora["t"] = lora
    weights = {"model.q_proj.lora_A.weight": torch.ones(2, 3), "model.q_proj.lora_B.weight": torch.ones(3, 2)}
    worker.lora_params = [(name, torch.nn.Parameter(torch.zeros_like(t))) for name, t in weights.items()]
    adapter, optimizer = tmp_path / HF_ADAPTER_DIRNAME, tmp_path / am.OPTIMIZER_DIRNAME
    am.write_peft_adapter(weights, lora, worker.base_model, adapter)
    am.write_optimizer_state("adamw", {}, optimizer)
    return worker, adapter, optimizer


def test_a_malformed_optimizer_key_is_refused_before_copying_the_adapter(checkpoint):
    """A parsed file with a foreign key used to escape as ValueError and cost every tenant the group."""
    worker, adapter, optimizer = checkpoint
    save_file({"exp_avg": torch.ones(1)}, str(optimizer / am.OPTIMIZER_FILES["adamw"]))
    with pytest.raises(StateMismatch, match="is not <PEFT key>"):
        worker.load_state("t", str(adapter), str(optimizer))
    assert all(torch.count_nonzero(p) == 0 for _, p in worker.lora_params)


@pytest.mark.parametrize("part", ["adapter", "optimizer"])
def test_a_rank_that_cannot_parse_a_file_reports_a_group_fault(checkpoint, part):
    """A short read on this rank does not mean that its peers also stopped before copying."""
    worker, adapter, optimizer = checkpoint
    path = adapter / ADAPTER_WEIGHTS_FILE if part == "adapter" else optimizer / am.OPTIMIZER_FILES["adamw"]
    path.write_bytes(b"short")
    with pytest.raises(SafetensorError):
        worker.load_state("t", str(adapter), str(optimizer))


@pytest.mark.parametrize("left", ["nothing", "another family's file"])
def test_a_rank_that_finds_no_optimizer_file_reports_a_group_fault(checkpoint, left):
    """The backend saw the tenant's family's file; this rank may not. Listing the directory on the
    rank turned "holds 0 optimizer state files" into StateMismatch on this rank alone, while a
    peer that still saw the file went on into the copy."""
    worker, adapter, optimizer = checkpoint
    if left == "nothing":
        (optimizer / am.OPTIMIZER_FILES["adamw"]).unlink()
    else:
        am.write_optimizer_state("dimuon", {}, optimizer)
    with pytest.raises(FileNotFoundError):
        worker.load_state("t", str(adapter), str(optimizer))
    assert all(torch.count_nonzero(p) == 0 for _, p in worker.lora_params)
