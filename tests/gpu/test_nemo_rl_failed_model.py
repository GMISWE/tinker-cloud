"""A non-finite gradient on the Megatron worker fails the model, on a live nemo_rl server through the
SDK: the step's future names the failure, the model's workers and GPU memory are released without its
delete, later requests on it are refused, and a new model trains on the same server.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_nemo_rl_failed_model.py -s
"""
import math
import os
import subprocess
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("nemo_rl")

from .conftest import unload
from .live_datums import N, PROMPT, sdk_ce_datum, token_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ROWS = 4
RELEASED_WITHIN_S = 30
RELEASED_BELOW_MIB = 1000


def _live_actors() -> list:
    from ray.util.state import list_actors

    return sorted(f"{actor.name or actor.class_name}:{actor.state}"
                  for actor in list_actors(limit=1000) if actor.state != "DEAD")


def _gpu_mib() -> list:
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True).stdout.split()
    return [int(mib) for mib in used]


@pytest.mark.parametrize("extreme_rows", [1, ROWS])
def test_a_non_finite_gradient_on_megatron_fails_the_model(live_sdk, extreme_rows):
    """Weights of 1e30 give an infinite gradient, which Megatron refuses on each rank that holds it
    ("found Inf in local grad norm") with the pass half run. With one extreme row a single rank raises.
    Regression guarded: the step failed as an ordinary request and the model kept its workers, where
    the next step raised from the rerun state machine, a worker died, and the next two models on the
    server could not be created (read 2026-12-09 on the base)."""
    import tinker
    from tinker import types

    ce = [sdk_ce_datum(types, tokens) for tokens in token_rows(ROWS)]
    extreme = [types.Datum(model_input=datum.model_input, loss_fn_inputs={
        "target_tokens": datum.loss_fn_inputs["target_tokens"],
        "weights": types.TensorData(data=[w * (1e30 if row < extreme_rows else 1.0)
                                          for w in datum.loss_fn_inputs["weights"].data],
                                    dtype="float32", shape=[N])}) for row, datum in enumerate(ce)]
    adam = tinker.AdamParams(learning_rate=1e-3)
    sample = dict(prompt=types.ModelInput.from_ints(token_rows(1)[0][:PROMPT]), num_samples=1,
                  sampling_params=types.SamplingParams(max_tokens=2))
    service = live_sdk("nemo_rl", NUM_GPUS="2", NEMORL_MEGATRON="1")
    server = live_sdk.servers[-1]
    client = service.create_lora_training_client(base_model=MODEL, rank=8).result()
    held = [client.model_id]   # the models to unload on the way out
    try:
        client.forward_backward(ce, "cross_entropy")
        print(f"\n[failed] rows={extreme_rows} first step: {client.optim_step(adam).result().metrics}")
        sampler = client.save_weights_and_get_sampling_client().result()
        print(f"[failed] a sample before: {sampler.sample(**sample).result().sequences[0].tokens}")
        print(f"[failed] before: actors {_live_actors()}, gpu MiB {_gpu_mib()}")
        assert max(_gpu_mib()) > RELEASED_BELOW_MIB   # the model holds GPU memory: the release below is read against it

        client.forward_backward(extreme, "cross_entropy")
        with pytest.raises(tinker.RequestFailedError) as failed:
            client.optim_step(adam).result()
        failed_at = time.monotonic()
        print(f"[failed] the step raised: {str(failed.value)[:400]}")
        assert client.model_id in str(failed.value) and "found Inf" in str(failed.value)

        while _live_actors() or max(_gpu_mib()) >= RELEASED_BELOW_MIB:
            assert time.monotonic() - failed_at < RELEASED_WITHIN_S, (_live_actors(), _gpu_mib())
            time.sleep(1)
        print(f"[failed] released {time.monotonic() - failed_at:.1f} s after the failure: "
              f"actors {_live_actors()}, gpu MiB {_gpu_mib()}")

        for name, submit in (("forward", lambda: client.forward(ce, "cross_entropy").result()),
                             ("optim_step", lambda: client.optim_step(adam).result()),
                             ("sample", lambda: sampler.sample(**sample).result())):
            with pytest.raises(tinker.APIStatusError) as refused:
                submit()
            print(f"[failed] {name} on the failed model: {refused.value.status_code} {str(refused.value)[:200]}")
            assert refused.value.status_code == 410, name

        unload(server, held.pop())   # asserts the unload's 200
        second = service.create_lora_training_client(base_model=MODEL, rank=8).result()
        held.append(second.model_id)
        second.forward_backward(ce, "cross_entropy")
        metrics = second.optim_step(adam).result().metrics
        print(f"[failed] a new model on the same server, its first step: {metrics}")
        assert math.isfinite(metrics["grad_norm"])
    finally:
        for model_id in held:
            unload(server, model_id)
