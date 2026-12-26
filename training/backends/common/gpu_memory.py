"""GPU memory as a rank reads it: of a pass, which a backend reports in the pass's result, and of one
moment (`held_now`), for a log.

A rank restarts the allocator's peaks when a pass starts and reads when it ends. The backend then
gives every request of the pass each reading as `<name>:max`, the largest over the ranks.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List

import torch


def restart_peaks() -> None:
    """Start a pass's window: the allocator's two peaks count from here."""
    torch.cuda.reset_peak_memory_stats()


def reading() -> Dict[str, int]:
    """This process's GPU memory in bytes. The two peaks are the allocator's highest levels since
    `restart_peaks`, the model included: tensors, and tensors with the blocks the allocator keeps.
    `gpu_device_used_bytes` is the device's total less its free memory now: every process on the
    GPU, with what CUDA and its libraries hold outside the allocator."""
    free, total = torch.cuda.mem_get_info()
    return {"gpu_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
            "gpu_reserved_peak_bytes": torch.cuda.max_memory_reserved(),
            "gpu_device_used_bytes": total - free}


def held_now_within(seconds: float, device: int) -> Dict[str, Any]:
    """`held_now`, or a TimeoutError after `seconds`. It runs in a thread of its own: a driver call that hangs then
    does not hold the caller, which may be the one call an actor runs at a time."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(held_now, device).result(timeout=seconds)
    finally:
        pool.shutdown(wait=False)


def held_now(device: int) -> Dict[str, Any]:
    """What GPU `device` (this process's index of it) holds now, in GiB. `allocated` and `reserved` are this process's
    allocator: its tensors, and those with the blocks it keeps. `free` is what no process has. `processes` is each
    process's share as the driver counts it, the largest first (None: the driver does not tell); it has no names,
    because in a container the driver's process ids are the host's.

    The caller names the device: PyTorch keeps the current one per thread. The device is read through the driver:
    `torch.cuda.mem_get_info` starts a CUDA context, about half a GiB, in a process that has none on it."""
    import pynvml
    pynvml.nvmlInit()
    try:
        gpu = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(device).uuid}")
        free = pynvml.nvmlDeviceGetMemoryInfo(gpu).free
        shares = [p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu)]
    finally:
        pynvml.nvmlShutdown()
    return {"allocated": _gib(torch.cuda.memory_allocated(device)), "reserved": _gib(torch.cuda.memory_reserved(device)),
            "free": _gib(free), "processes": None if None in shares else sorted(map(_gib, shares), reverse=True)}


def _gib(count: int) -> float:
    return round(count / 2**30, 2)


@contextlib.contextmanager
def pass_reading() -> Iterator[Dict[str, int]]:
    """For a rank that runs the whole pass in one call: the pass runs inside this block, and the
    yielded dict holds `reading()` when the block has ended. A rank whose pass and read are two
    calls uses `restart_peaks` and `reading`."""
    restart_peaks()
    memory: Dict[str, int] = {}
    yield memory
    memory.update(reading())


def largest_over_ranks(readings: List[Dict[str, int]]) -> Dict[str, int]:
    """The ranks' readings as a pass's metrics: `<name>:max` for each name."""
    return {f"{name}:max": max(r[name] for r in readings) for name in readings[0]}
