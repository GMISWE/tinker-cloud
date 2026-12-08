"""verl's clipped losses read the call's clip range on 4 GPUs, through the SDK and this tree's own server.

Every sampler logprob is -60, so every ratio is above any upper bound. cispo is then -high * sum(lp * A), and
ppo with advantage 1 is -high * sum(A): the same batch under high 4 and 2 gives losses in the ratio 2.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_verl_clipped_losses.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("verl")
import torch

if torch.cuda.device_count() < 4:
    pytest.skip("needs 4 GPUs", allow_module_level=True)

from .conftest import unload
from .live_datums import MASK, sdk_rl_datum, token_rows
from .verl_smollm3 import NUM_GPUS, STUDENT

SAMPLER_LOGPROB = -60.0


def test_the_loss_follows_the_calls_upper_bound(live_sdk):
    from tinker import types

    service = live_sdk("verl", NUM_GPUS=str(NUM_GPUS))
    client = service.create_lora_training_client(base_model=STUDENT, rank=0).result()
    try:
        batch = [sdk_rl_datum(types, t, [SAMPLER_LOGPROB * m for m in MASK]) for t in token_rows(4)]
        for loss_fn in ("cispo", "ppo"):
            loss = {}
            for high in (4.0, 2.0):
                result = client.forward_backward(batch, loss_fn, loss_fn_config={"clip_high_threshold": high}).result()
                loss[high] = result.metrics["loss:sum"]
                print(f"\n[clip] {loss_fn} high={high}: loss:sum {loss[high]:.6f} metrics {dict(result.metrics)}")
            print(f"[clip] {loss_fn} ratio {loss[4.0] / loss[2.0]:.6f}")
            assert loss[4.0] / loss[2.0] == pytest.approx(2.0, rel=1e-3)
        metrics = client.forward_backward(batch, "ppo").result().metrics
        assert (metrics["clip_low_threshold:unique"], metrics["clip_high_threshold:unique"]) == pytest.approx((0.8, 1.2))
        ppo = metrics["loss:sum"]
        print(f"[clip] ppo default range: loss:sum {ppo:.6f}, -1.2 * sum(A) {-1.2 * 4 * sum(MASK):.6f}")
        assert ppo == pytest.approx(-1.2 * 4 * sum(MASK), rel=1e-3)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
