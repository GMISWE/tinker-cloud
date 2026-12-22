"""The losses a nemo_rl optimizer step trains with, as the split train API calls them: each returns its rows'
logprobs and losses beside the scalar loss, the rows add up to that loss, and the loss divides by 1. CPU
batches of 3 rows; the third has sample_mask 0, as a padding row does."""
import importlib.util
from types import SimpleNamespace

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("nemo_rl") is None:
    pytest.skip("torch / nemo_rl not installed", allow_module_level=True)

import torch
from nemo_rl.algorithms.loss.interfaces import CURR_LOGPROBS_KEY, ROW_OUTPUTS_KEY
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

from tinkercloud.training.backends.nemo_rl.backend import _step_loss_fn
from tinkercloud.training.backends.nemo_rl.loss_config import ROW_LOSS, TINKER_PG_LOSS_DEFAULTS
from tinkercloud.training.backends.nemo_rl.losses import TinkerSumPGLoss

LOSS_FNS = ("cross_entropy", "importance_sampling", "ppo", "cispo")
ROWS, POSITIONS = 3, 6
# Read 2026-12-21, the first run: the largest gaps the tolerances must cover (float32).
REL = 1e-5


def _loss(loss_fn):
    """The loss object the backend's step builds for `loss_fn` at Tinker's default clip range."""
    handle = SimpleNamespace(config={"loss_fn": dict(TINKER_PG_LOSS_DEFAULTS)},
                             loss_fn=TinkerSumPGLoss(dict(TINKER_PG_LOSS_DEFAULTS)))
    return _step_loss_fn(handle, loss_fn, None)


def _batch():
    """(the model's logprobs [ROWS, POSITIONS], the batch): random logprobs, sampling logprobs within the
    ratio clamp of them, nonzero advantages; row 1 masks out two positions, row 2 has sample_mask 0."""
    g = torch.Generator().manual_seed(0)
    curr = -torch.rand(ROWS, POSITIONS, generator=g) * 3
    sampled = curr + 0.3 * torch.randn(ROWS, POSITIONS, generator=g)
    first = torch.zeros(ROWS, 1)
    token_mask = torch.ones(ROWS, POSITIONS)
    token_mask[1, 2:4] = 0
    batch = BatchedDataDict({
        "input_ids": torch.randint(0, 100, (ROWS, POSITIONS + 1), generator=g),
        "advantages": torch.cat([first, torch.randn(ROWS, POSITIONS, generator=g)], 1),
        "prev_logprobs": torch.cat([first, sampled], 1),
        "generation_logprobs": torch.cat([first, sampled], 1),
        "reference_policy_logprobs": torch.zeros(ROWS, POSITIONS + 1),
        "token_mask": torch.cat([first, token_mask], 1),
        "sample_mask": torch.tensor([1.0, 1.0, 0.0])})
    return curr, batch


def _call(loss, curr, batch):
    """The loss as the split worker calls it: both global counts at the placeholder 1."""
    one = torch.tensor(1.0)
    return loss(next_token_logprobs=curr, data=batch, global_valid_seqs=one, global_valid_toks=one)


def _row(batch, i):
    return BatchedDataDict({k: v[i:i + 1] for k, v in batch.items()})


@pytest.mark.parametrize("loss_fn", LOSS_FNS)
def test_the_loss_returns_each_rows_logprobs_and_loss(loss_fn):
    """Regression guarded: a loss that returns no row outputs (the forward_backward then has no logprobs or
    loss:sum to return), logprobs other than the ones it trained on, or outputs it does not declare (the
    worker drops an undeclared one)."""
    loss = _loss(loss_fn)
    curr, batch = _batch()
    _, metrics = _call(loss, curr, batch)
    rows = metrics[ROW_OUTPUTS_KEY]
    assert [r.tolist() for r in rows[CURR_LOGPROBS_KEY]] == curr.tolist()
    assert len(rows[ROW_LOSS]) == ROWS
    assert loss.row_output_kinds[CURR_LOGPROBS_KEY] == "token" and loss.row_output_kinds[ROW_LOSS] == "sample"


@pytest.mark.parametrize("loss_fn", LOSS_FNS)
def test_each_rows_loss_is_its_own_and_they_sum_to_the_loss(loss_fn):
    """Regression guarded: a row loss that is the batch's loss spread evenly, one that counts the padding
    row, or a term of the objective (the KL, the clip) left out of the rows, so loss:sum is not the loss
    the gradient came from."""
    loss = _loss(loss_fn)
    curr, batch = _batch()
    total, metrics = _call(loss, curr, batch)
    row_loss = metrics[ROW_OUTPUTS_KEY][ROW_LOSS]
    alone = [_call(loss, curr[i:i + 1], _row(batch, i))[0].item() for i in range(ROWS)]
    print(f"{loss_fn}: rows {row_loss}, alone {alone}, sum {sum(row_loss)}, loss {total.item()}")
    assert row_loss[:2] == pytest.approx(alone[:2], rel=REL)
    assert row_loss[2] == 0.0 and alone[2] == 0.0
    assert sum(row_loss) == pytest.approx(total.item(), rel=REL)
    assert len({round(r, 4) for r in row_loss[:2]}) == 2   # the rows differ, so the check above can tell


@pytest.mark.parametrize("loss_fn", LOSS_FNS)
@pytest.mark.parametrize("count", [1, 7, 1000])
def test_the_loss_divides_by_one(loss_fn, count):
    """Regression guarded: a reduction that divides by the step's token or sequence count; finish_train_step
    scales the gradients by it, so the client's per-token sum becomes a mean."""
    n = torch.tensor(float(count))
    divisor = _loss(loss_fn).objective_reduction.loss_divisor(
        global_valid_toks=n, global_valid_seqs=n, global_objective_denominator=None)
    assert divisor.item() == 1.0


@pytest.mark.parametrize("loss_fn", LOSS_FNS)
def test_every_metric_the_loss_returns_has_a_normalization(loss_fn):
    """Regression guarded: a metric the loss does not declare, such as the clamp count the PG loss adds; the
    split worker's finish scales an undeclared metric like the gradient, so a count is no longer a count
    once that divisor is not 1."""
    loss = _loss(loss_fn)
    _, metrics = _call(loss, *_batch())
    assert set(metrics) - {ROW_OUTPUTS_KEY} <= set(loss.metric_normalizations)


@pytest.mark.parametrize("loss_fn", LOSS_FNS)
def test_the_reduction_counts_the_positions_that_carry_a_weight(loss_fn):
    """Regression guarded: the parent's count, the sum of token_mask. cross_entropy's token_mask holds the
    client's signed weights; at a sum of zero or less the DTensor worker's finish raises "no valid response
    tokens" on a step that trained, and the backend's stand-in tests cannot see that worker."""
    _, batch = _batch()
    batch["token_mask"][0, 1:] = torch.tensor([0.5, -0.7, 0.0, -2.0, 0.0, 0.0])
    sequences, tokens, contribution = _loss(loss_fn).objective_reduction.local_counts(batch)
    # row 0: three weighted positions; row 1: POSITIONS less the two masked; row 2: sample_mask 0
    assert (sequences.item(), tokens.item(), contribution.item()) == (2.0, 3.0 + POSITIONS - 2, 3.0 + POSITIONS - 2)
