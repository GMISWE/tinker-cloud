"""Stand-ins for a NemoRLBackend optimizer step with no GPU: a policy whose `train` returns or raises
what the test queued, an engine and worker groups that record their calls in one log, and the step's
GPU helpers replaced. What a test reads is which calls ran and in what order, not numbers."""
import asyncio
import threading

from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl.backend import NemoRLBackend, NemoRLHandle
from tinkercloud.training.models.requests import AdamParams
from tests.datums import ce_datum
from tests.fakes.nemo_rl_cluster import Cluster


class Batch:
    size = 1

    def keys(self):
        return {"input_ids"}


class Converter:
    def forward_to_backend(self, data, config):
        return Batch()

    def forward_backward_to_backend(self, data, loss_fn, config, image_preprocessor=None):
        return Batch()

    def backend_to_forward_result(self, result, data, loss_fn):
        return result

    def backend_to_forward_backward_result(self, train_result, data, loss_fn):
        return {"metrics": {}, "grad_norm": train_result["grad_norm"]}


class WorkerGroup:
    """Records `<name>.kill(force=...)`. `hold` blocks the shutdown until set; `error` is raised by the
    first shutdown only."""

    def __init__(self, name, log):
        self.name, self.log = name, log
        self.hold = None
        self.entered = threading.Event()
        self.error = None

    def shutdown(self, cleanup_method=None, timeout=30.0, force=False):
        self.log.append(f"{self.name}.kill(force={force})")
        self.entered.set()
        if self.hold is not None:
            assert self.hold.wait(10), "the shutdown was never released"
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        return True


class Policy:
    """`outcomes`: what each `train` call returns (a gradient norm) or raises (an exception), in order.
    `hold` blocks `train` until set."""

    def __init__(self, log):
        self.log = log
        self.outcomes = []
        self.hold = None
        self.entered = threading.Event()
        self.worker_group = WorkerGroup("policy", log)

    def prepare_for_training(self):
        self.log.append("policy.prepare_for_training")

    def train(self, data, loss_fn, eval_mode, gbs):
        self.log.append("policy.train")
        self.entered.set()
        if self.hold is not None:
            assert self.hold.wait(10), "train was never released"
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return {"loss": 0.0, "grad_norm": outcome, "curr_logprobs": []}

    def get_logprobs(self, batch):
        self.log.append("policy.get_logprobs")
        return []

    def offload_after_refit(self):
        self.log.append("policy.offload_after_refit")

    def shutdown(self):
        self.log.append("policy.shutdown")


class Engine:
    """The colocated generation engine: its sleep, its wake and its worker group."""

    def __init__(self, log):
        self.log = log
        self.worker_group = WorkerGroup("engine", log)

    def finish_generation(self):
        self.log.append("engine.sleep")

    def prepare_for_generation(self, tags=None):
        self.log.append("engine.wake")

    def shutdown(self):
        self.log.append("engine.shutdown")
        return True


def make_rig(monkeypatch, megatron: bool):
    """(backend, handle, log) for a colocated model on the Megatron or the DTensor worker. `log` holds every
    call on the policy, the engine, their worker groups and the clusters, and "refit" for each refit."""
    log = []

    async def refit(handle):
        log.append("refit")

    monkeypatch.setattr(nb, "_concatenate_batches", lambda batches: batches[0])
    monkeypatch.setattr(nb, "_maybe_pad_batch", lambda batch, *a: batch)
    monkeypatch.setattr(nb, "_set_learning_rate", lambda policy, lr: None)
    monkeypatch.setattr(nb, "_warn_on_adam_mismatch", lambda h, params: None)
    monkeypatch.setattr(nb, "_ensure_dyn_mb_budget", lambda h, data: None)
    monkeypatch.setattr(nb, "_step_loss_fn", lambda h, config: None)
    monkeypatch.setattr(nb, "_extract_loss_fn_outputs", lambda lp, data, n: [])
    monkeypatch.setattr(nb, "_refit", refit)
    backend = NemoRLBackend()
    backend._converter = Converter()
    handle = NemoRLHandle(
        model_id="m", backend_type="nemo_rl", policy=Policy(log), policy_generation=Engine(log),
        cluster=Cluster("cluster.train", log), inference_cluster=Cluster("cluster.inference", log),
        colocated_inference=True,
        config={"policy": {"train_micro_batch_size": 1, "megatron_cfg": {"enabled": megatron},
                           "dtensor_cfg": {"context_parallel_size": 1}}, "checkpointing": {}})
    return backend, handle, log


async def step(backend, handle):
    """One forward_backward and the optimizer step behind it; returns the step's result or raises its error."""
    await backend.forward_backward(handle, [ce_datum([1, 2, 3])], "cross_entropy")
    return await backend.apply_optimizer_step(handle, AdamParams(learning_rate=1e-4))


def run(rig, body):
    """Run `body(backend, handle, log)` with the model's scheduler open; whatever is held is released at the end."""
    backend, handle, log = rig

    async def main():
        backend._open_scheduler(handle)
        try:
            await body(backend, handle, log)
        finally:
            for held in (handle.policy, handle.policy.worker_group, handle.policy_generation.worker_group):
                if held.hold is not None:
                    held.hold.set()
            await backend.close()
    asyncio.run(main())
