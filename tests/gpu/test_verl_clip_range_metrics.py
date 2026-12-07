"""A verl cispo forward_backward reports the clip range it ran with, through the SDK and this tree's
own server: the call's range, or Tinker's default when the call sends none.

  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_verl_clip_range_metrics.py -s
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("verl")

from .conftest import unload
from .live_datums import MASK, sdk_rl_datum, token_rows
from .verl_smollm3 import NUM_GPUS, STUDENT


def test_a_cispo_pass_reports_its_clip_range(live_sdk):
    """The result held no clip keys, and before that keys with no reduction, which the server refused."""
    from tinker import types

    service = live_sdk("verl", NUM_GPUS=str(NUM_GPUS))
    client = service.create_lora_training_client(base_model=STUDENT, rank=0).result()
    try:
        batch = [sdk_rl_datum(types, t, [-m for m in MASK]) for t in token_rows(4)]
        for config, reported in [({"clip_low_threshold": 0.5, "clip_high_threshold": 2.0}, (0.5, 2.0)),
                                 (None, (0.0, 4.0))]:
            metrics = dict(client.forward_backward(batch, "cispo", loss_fn_config=config).result().metrics)
            print(f"\n[reported] cispo config {config}: metrics {metrics}")
            assert (metrics["clip_low_threshold:unique"], metrics["clip_high_threshold:unique"]) == pytest.approx(reported)
    finally:
        unload(live_sdk.servers[-1], client.model_id)
