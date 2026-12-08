from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file, save_file

OPTIMIZER_DIRNAME = "optimizer"
ADAMW_FILE = "adamw.safetensors"
ADAMW_FIELDS = ("exp_avg", "exp_avg_sq", "step")


def write_adamw_state(root: Path, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
    """Replace `root/optimizer/adamw.safetensors`. An empty state is the file before the first step."""
    flat: Dict[str, torch.Tensor] = {}
    for name, fields in state.items():
        if set(fields) != set(ADAMW_FIELDS):
            raise ValueError(f"{name} has fields {sorted(fields)}, not {sorted(ADAMW_FIELDS)}")
        for field in ADAMW_FIELDS:
            flat[f"{name}.{field}"] = fields[field].contiguous()
    dest = root / OPTIMIZER_DIRNAME
    dest.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(dest / ADAMW_FILE), metadata={"format": "pt"})


def read_adamw_state(root: Path) -> Dict[str, Dict[str, torch.Tensor]]:
    """The inverse of write_adamw_state. A missing field or an unknown suffix is an error."""
    path = root / OPTIMIZER_DIRNAME / ADAMW_FILE
    loaded = load_file(str(path))
    state: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, tensor in loaded.items():
        name, _, field = key.rpartition(".")
        if field not in ADAMW_FIELDS or not name:
            raise ValueError(f"{path}: key {key!r} is not <parameter>.<{'|'.join(ADAMW_FIELDS)}>")
        state.setdefault(name, {})[field] = tensor
    for name, fields in state.items():
        if set(fields) != set(ADAMW_FIELDS):
            raise ValueError(f"{path}: {name} has fields {sorted(fields)}, not {sorted(ADAMW_FIELDS)}")
    return state
