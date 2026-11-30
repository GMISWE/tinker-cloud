"""Qwen3.5 under FSDP2 keeps its LoRA in fp32, inside its decoder layer's FSDP unit: the adapter and AdamW's
state are fp32, and an update far below bf16's spacing moves the adapter. 2 training ranks, no vLLM.

Needs the Automodel training env and >= 2 GPUs (skipped without either) and Qwen/Qwen3.5-9B-Base in the HF
cache (fails at collection without it); starts its own Ray instance. Run on a GPU pod (the model builds in about 4 minutes):
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_automodel_qwen3_5_fp32_lora.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import re

import pytest

pytest.importorskip("nemo_automodel", reason="needs the Automodel training env")
import torch

if torch.cuda.device_count() < 2:
    pytest.skip("needs >= 2 GPUs", allow_module_level=True)

from tinkercloud.training.backends.automodel.config import AutomodelConfig
from tinkercloud.training.backends.automodel.converter import coalesce, convert_request
from tinkercloud.training.backends.automodel.lora import lora_spec, model_lora
from tinkercloud.training.backends.automodel.worker import AutomodelWorker
from tinkercloud.training.models.requests import AdamParams, LoraConfig
from tinkercloud.training.utils.model_config import read_raw_hf_config
from tests.datums import random_ce_datum
from tests.gpu.automodel_group import Group

MODEL = "Qwen/Qwen3.5-9B-Base"
RAW = read_raw_hf_config(MODEL)
LAYERS = RAW["text_config"]["num_hidden_layers"]
LORA = model_lora(lora_spec(LoraConfig(rank=32), "adamw"), RAW)
RANKS = 2
CONFIG = AutomodelConfig(train_gpus=RANKS, max_loras=1, max_lora_rank=32, max_cpu_loras=1, micro_batch_rows=2,
                         activation_checkpointing=False)
# AdamW's first update of an element is about lr. The worker inits lora_A with kaiming_uniform_(a=sqrt(5))
# (worker._init_lora): bound 1/sqrt(fan_in), 1/64 at hidden size 4096, so |A| ~ 1e-2, where bf16's spacing is
# about 6e-5: an lr-sized step rounds back.
LR = 1e-6


def test_qwen3_5_lora_stays_fp32_in_its_layer_unit_and_takes_an_update_below_bf16_spacing():
    """The LoRA parameters and AdamW's state are fp32; no FSDP unit is a LoRA module and every decoder layer
    is one; AdamW's second step at LR (the first with a gradient on lora_A) moves most lora_A elements, which bf16
    storage would round back."""
    class Probe(AutomodelWorker):   # defined in the test: see Group's docstring
        def layout(self):
            from torch.distributed.fsdp import FSDPModule
            units = [n for n, m in self.model.named_modules() if isinstance(m, FSDPModule)]
            return {"lora_dtypes": sorted({str(p.dtype) for _, p in self.lora_params}),
                    "lora_units": [n for n in units if "lora_" in n],
                    "layer_units": len([n for n in units if re.fullmatch(r".*language_model\.layers\.\d+", n)])}

        def adam_state_dtypes(self):
            state = self.optimizers["adamw"].state
            return sorted({str(v.dtype) for p in state for k, v in state[p].items() if k != "step"})

    grp = Group(MODEL, LORA, CONFIG, {"t": (1234, LORA)}, Probe)
    try:
        layouts = grp.each("layout")
        print("layouts", layouts)
        for layout in layouts:
            assert layout["lora_dtypes"] == ["torch.float32"]
            assert layout["lora_units"] == []
            assert layout["layer_units"] == LAYERS

        g = torch.Generator().manual_seed(0)
        batch = coalesce([convert_request([random_ce_datum(g, n) for n in (64, 48, 80, 33)], "cross_entropy")], RANKS)
        adam = AdamParams(learning_rate=LR, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=0.0)

        grp.fwd_bwd("t", batch)
        grp.optim("t", adam)   # lora_B starts at zero, so lora_A's first gradient is zero: this step moves B only
        before = grp.lora("t")
        grp.fwd_bwd("t", batch)
        grp.optim("t", adam)
        after = grp.lora("t")
        for dtypes in grp.each("adam_state_dtypes"):
            assert dtypes == ["torch.float32"]

        names = [n for n in before if ".lora_A." in n]
        moved = sum(int((after[n] != before[n]).sum()) for n in names)
        total = sum(before[n].numel() for n in names)
        print(f"lora_A elements moved by the second step at lr {LR}: {moved}/{total} = {moved / total:.4f}")
        assert moved / total >= 0.9
    finally:
        grp.kill()
