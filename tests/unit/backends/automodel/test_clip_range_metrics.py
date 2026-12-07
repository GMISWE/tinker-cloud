"""An automodel pass of a clipped loss reports its clip range in every request's result, forward and
forward_backward alike; a pass of a loss with no clip reports none. The ranks are stand-ins."""
import pytest
import torch

from tinkercloud.training.core.loss_registry import clip_thresholds
from tests.datums import ce_datum, rl_datum
from tests.unit.backends.automodel.test_backend import run, wired

TOKENS = [5, 6, 7]


def datum(loss_fn):
    if loss_fn == "cross_entropy":
        return ce_datum(TOKENS)
    extra = {"sequence_ratio_mask": [1.0] * len(TOKENS)} if loss_fn == "gspo" else {}
    return rl_datum(TOKENS, TOKENS, [-1.0] * len(TOKENS), [1.0] * len(TOKENS), **extra)


def with_gspo_outputs(ranks):
    """The stand-in ranks return no per-sequence gspo diagnostics; give each row a zero."""
    inner = ranks._run

    def run_pass(kind, tenant, shards, clip):
        outs = inner(kind, tenant, shards, clip)
        for out, shard in zip(outs, shards, strict=True):
            out["seq_log_ratio"] = torch.zeros(shard.num_rows)
            out["seq_clipped"] = torch.zeros(shard.num_rows)
        return outs

    ranks._run = run_pass


def clip_keys(result):
    return {k: v for k, v in result["metrics"].items() if k.startswith("clip_")}


@pytest.mark.parametrize("op", ["forward_backward", "forward"])
@pytest.mark.parametrize("loss_fn, cfg", [
    ("ppo", {"clip_low_threshold": 0.5, "clip_high_threshold": 3.0}),
    ("ppo", None),
    ("cispo", {"clip_high_threshold": 2.0}),
    ("gspo", None),
])
def test_a_clipped_pass_reports_its_range(tmp_path, op, loss_fn, cfg):
    """The ranks received the range and the result did not say which, so a client could not read the
    range a pass ran with, least of all a default the server chose."""
    async def go():
        backend, ranks, handle = wired(tmp_path)
        with_gspo_outputs(ranks)
        result = await getattr(backend, op)(handle, [datum(loss_fn)], loss_fn, cfg)
        low, high = clip_thresholds(loss_fn, cfg)
        assert clip_keys(result) == {"clip_low_threshold:unique": low, "clip_high_threshold:unique": high}
        assert ranks.passes[-1][2] == (low, high), "the result names a range the ranks did not run with"
        await backend.close()
    run(go())


@pytest.mark.parametrize("op", ["forward_backward", "forward"])
@pytest.mark.parametrize("loss_fn", ["cross_entropy", "importance_sampling"])
def test_a_pass_with_no_clip_reports_no_range(tmp_path, op, loss_fn):
    """A result built with the default range for any loss would report 0.8 and 1.2 for a pass that
    clipped nothing."""
    async def go():
        backend, _, handle = wired(tmp_path)
        result = await getattr(backend, op)(handle, [datum(loss_fn)], loss_fn)
        assert clip_keys(result) == {}
        await backend.close()
    run(go())
