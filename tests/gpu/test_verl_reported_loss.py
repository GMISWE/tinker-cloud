"""What a verl forward_backward reports as `loss:sum`, through the SDK and this tree's own server:
the sum of the loss over the call's datums, whatever their number against the number of GPUs.

cross_entropy is minus the weighted sum of the logprobs the pass returns. With the sampler logprobs
equal to the model's own, importance_sampling is minus the sum of the advantages.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_verl_reported_loss.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("verl")
import torch

if torch.cuda.device_count() < 4:
    pytest.skip("needs 4 GPUs", allow_module_level=True)

from .conftest import unload
from .live_datums import MASK, sdk_ce_datum, sdk_rl_datum, token_rows
from .verl_smollm3 import NUM_GPUS, STUDENT


def test_loss_sum_is_the_sum_over_the_datums(live_sdk):
    """A loss that is right for one datum and scaled by the number of ranks for more passes the
    one-datum tests the suite had."""
    from tinker import types

    service = live_sdk("verl", NUM_GPUS=str(NUM_GPUS))
    client = service.create_lora_training_client(base_model=STUDENT, rank=0).result()
    try:
        for rows in (8, 5, 1):
            data = token_rows(rows)
            ce = client.forward_backward([sdk_ce_datum(types, t) for t in data], "cross_entropy").result()
            own = [list(o["logprobs"].data) for o in ce.loss_fn_outputs]
            expected = -sum(m * lp for row in own for m, lp in zip(MASK, row, strict=True))
            print(f"\n[reported] rows={rows} cross_entropy: sum {expected}, loss:sum {ce.metrics['loss:sum']}"
                  f" all {dict(ce.metrics)}")
            assert ce.metrics["loss:sum"] == pytest.approx(expected, rel=1e-4)

            matched = [sdk_rl_datum(types, t, lp) for t, lp in zip(data, own, strict=True)]
            rl = client.forward_backward(matched, "importance_sampling").result()
            print(f"[reported] rows={rows} importance_sampling: sum {-sum(MASK) * rows}, loss:sum {rl.metrics['loss:sum']}")
            assert rl.metrics["loss:sum"] == pytest.approx(-sum(MASK) * rows, rel=1e-4)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
