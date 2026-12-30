"""Stand-ins for a NemoRLBackend optimizer step with no GPU: a policy whose split train calls record themselves
and return or raise what the test queued, an engine and worker groups that record their calls in one log, and
the step's GPU helpers replaced. The batch is built from the datums without NeMo RL, and the result goes
through the real converter, so a test reads which calls ran and in what order, and what the backend made of
the rows the policy returned."""
import asyncio
import threading

import torch

from tinkercloud.training.backends.nemo_rl import backend as nb
from tinkercloud.training.backends.nemo_rl.backend import NemoRLBackend, NemoRLHandle
from tinkercloud.training.backends.nemo_rl.converter import NemoRLDataConverter, _full_sequence_tokens
from tinkercloud.training.models.requests import AdamParams
from tests.datums import ce_datum
from tests.fakes.nemo_rl_cluster import Cluster


class Batch:
    """A converted batch with the fields the backend reads and pads, without NeMo RL's BatchedDataDict."""

    def __init__(self, fields):
        self.fields = fields

    @property
    def size(self):
        return self.fields["input_ids"].shape[0]

    def __contains__(self, key):
        return key in self.fields

    def __getitem__(self, key):
        return self.fields[key]

    def __setitem__(self, key, value):
        self.fields[key] = value


def batch_of(data):
    """The datums as the converter lays them out: each row the tokens and the last target, position p's mask
    weighting target p (position 0 none); `sample_mask` 1. A datum's mask is its `weights`, else its `mask`,
    else 1 at every position."""
    rows = [_full_sequence_tokens(d)[0] for d in data]
    width = max(len(r) for r in rows)
    input_ids = torch.zeros(len(rows), width, dtype=torch.long)
    token_mask = torch.zeros(len(rows), width)
    for i, (row, datum) in enumerate(zip(rows, data)):
        input_ids[i, :len(row)] = row
        mask = datum.loss_fn_inputs.get("weights") or datum.loss_fn_inputs.get("mask")
        token_mask[i, 1:len(row)] = torch.tensor(mask.values) if mask is not None else 1.0
    return Batch({"input_ids": input_ids, "input_lengths": torch.tensor([len(r) for r in rows]),
                  "token_mask": token_mask, "sample_mask": torch.ones(len(rows))})


class Converter(NemoRLDataConverter):
    """The real result conversion over batches built by `batch_of`."""

    def forward_to_backend(self, data, config):
        return batch_of(data)

    def forward_backward_to_backend(self, data, loss_fn, config, image_preprocessor=None):
        return batch_of(data)

    def backend_to_forward_result(self, result, data, loss_fn):
        return result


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


def rows_of(batch, loss_fn):
    """What the split train API returns for `batch` under the stand-in loss: each row's logprobs are its
    target tokens as floats (so a test can tell the rows apart), its loss the sum of its mask, its clamp
    count 1 (cross_entropy: none). Unlike the real losses, a padding row (sample_mask 0) reports them too,
    so a result that counts the padding rows differs."""
    return nb.StepRows(
        logprobs=list(batch["input_ids"][:, 1:].float().unbind(0)),
        loss=batch["token_mask"][:, 1:].sum(-1).tolist(),
        clamped=None if loss_fn == "cross_entropy" else [1.0] * batch.size,
        input_lengths=batch["input_lengths"].tolist())


class Policy:
    """The policy's split train calls, recorded in the log. `outcomes`: what each `finish_train_step` returns
    (a gradient norm) or raises (an exception), in order; `hold` blocks it until set. `microbatch_errors`:
    what each `train_microbatch` raises, in order, None for one that returns. `abort_error`: what
    `abort_train_step` raises; `begin_error`: what the next `begin_train_step` raises. `prepare_error`: what the next
    `prepare_for_training` raises. `begun` holds each step's (loss, gbs, mbs); `trained` each batch sent."""

    def __init__(self, log):
        self.log = log
        self.outcomes = []
        self.microbatch_errors = []
        self.abort_error = None
        self.begin_error = None
        self.prepare_error = None
        self.hold = None
        self.entered = threading.Event()
        self.begun = []
        self.trained = []
        self.worker_group = WorkerGroup("policy", log)

    def prepare_for_training(self):
        self.log.append("policy.prepare_for_training")
        if self.prepare_error is not None:
            error, self.prepare_error = self.prepare_error, None
            raise error

    def begin_train_step(self, loss_fn, gbs, mbs):
        self.log.append("policy.begin_train_step")
        if self.begin_error is not None:
            error, self.begin_error = self.begin_error, None
            raise error
        self.begun.append((loss_fn, gbs, mbs))

    def train_microbatch(self, batch):
        self.log.append("policy.train_microbatch")
        error = self.microbatch_errors.pop(0) if self.microbatch_errors else None
        if error is not None:
            raise error
        self.trained.append(batch)
        return rows_of(batch, self.begun[-1][0])

    def abort_train_step(self):
        self.log.append("policy.abort_train_step")
        if self.abort_error is not None:
            raise self.abort_error

    def finish_train_step(self):
        self.log.append("policy.finish_train_step")
        self.entered.set()
        if self.hold is not None:
            assert self.hold.wait(10), "finish_train_step was never released"
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def get_logprobs(self, batch):
        self.log.append("policy.get_logprobs")
        return []

    def get_reference_policy_logprobs(self, batch):
        self.log.append("policy.get_reference_policy_logprobs")
        return {"reference_logprobs": torch.zeros(batch.size, batch["input_ids"].shape[1])}

    def save_checkpoint(self, weights_path, optimizer_path, *, is_final_checkpoint):
        self.log.append("policy.save_checkpoint")

    def finalize_async_save(self):
        self.log.append("policy.finalize_async_save")

    def offload_after_refit(self):
        self.log.append("policy.offload_after_refit")

    def shutdown(self):
        self.log.append("policy.shutdown")


class Engine:
    """The generation engine: its sleep, its wake and its worker group. The next wake or sleep reports a
    failure as VllmGeneration does, by returning False, when `wake_fails` or `sleep_fails` is set."""

    def __init__(self, log):
        self.log = log
        self.wake_fails = False
        self.sleep_fails = False
        self.worker_group = WorkerGroup("engine", log)

    def finish_generation(self):
        self.log.append("engine.sleep")
        failed, self.sleep_fails = self.sleep_fails, False
        return not failed

    def prepare_for_generation(self, tags=None):
        self.log.append("engine.wake")
        failed, self.wake_fails = self.wake_fails, False
        return not failed

    def shutdown(self):
        self.log.append("engine.shutdown")
        return True


def make_rig(monkeypatch, megatron: bool, colocated: bool = True, dp: int = 1, mbs: int = 1, lora: bool = True):
    """(backend, handle, log) for a model on the Megatron or the DTensor worker, its engine colocated or on
    its own GPUs; `lora` is the Megatron worker's. `log` holds every call on the policy, the engine, their
    worker groups and the clusters, "refit" for each refit, "policy.set_learning_rate(<lr>)" for each
    learning rate set and "policy.pause_train_step" for each step the Megatron worker paused."""
    log = []

    def pause_megatron_step(policy, policy_generation):
        log.append("policy.pause_train_step")
        nb._wake(policy_generation)

    async def refit(handle):
        log.append("refit")

    monkeypatch.setattr(nb, "_begin_step", lambda policy, loss_fn, gbs, mbs: policy.begin_train_step(loss_fn, gbs, mbs))
    monkeypatch.setattr(nb, "_train_microbatch", lambda policy, batch: policy.train_microbatch(batch))
    monkeypatch.setattr(nb, "_abort_step", lambda policy: policy.abort_train_step())
    monkeypatch.setattr(nb, "_finish_step", lambda policy: policy.finish_train_step())
    monkeypatch.setattr(nb, "_set_learning_rate", lambda policy, lr: log.append(f"policy.set_learning_rate({lr})"))
    monkeypatch.setattr(nb, "_warn_on_adam_mismatch", lambda h, params: None)
    monkeypatch.setattr(nb, "_ensure_dyn_mb_budget", lambda h, data: None)
    # the loss object stands for its name: the stand-in policy shapes its rows by it
    monkeypatch.setattr(nb, "_step_loss_fn", lambda h, loss_fn, config: loss_fn)
    monkeypatch.setattr(nb, "_refit", refit)
    monkeypatch.setattr(nb, "_pause_megatron_step", pause_megatron_step)
    monkeypatch.setattr(nb, "_held_by_rank", lambda policy: [])
    monkeypatch.setattr(nb, "_copy_weights_to_reference", lambda policy: None)
    monkeypatch.setattr(nb, "export_hf_adapter", lambda *a: None)
    backend = NemoRLBackend()
    backend._converter = Converter()
    handle = NemoRLHandle(
        model_id="m", backend_type="nemo_rl", policy=Policy(log), policy_generation=Engine(log),
        cluster=Cluster("cluster.train", log), inference_cluster=Cluster("cluster.inference", log),
        colocated_inference=colocated, train_dp=dp,
        config={"policy": {"train_micro_batch_size": mbs, "megatron_cfg": {"enabled": megatron, "peft": {"enabled": lora}},
                           "automodel_cfg": {"context_parallel_size": 1}}})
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
