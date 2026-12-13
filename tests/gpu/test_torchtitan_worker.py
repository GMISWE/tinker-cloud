"""The TorchTitan backend on real weights (Qwen3-0.6B-Base, float32 weights, bfloat16 compute), on
1 rank and on 2: log-probabilities against transformers, the loss identity, gradients that add over
calls, the optimizer step's values, and the checkpoint round trip. Every test reads the two runs the
`runs` fixture makes, one model per rank count.

"Update" below is the weight change of one AdamW step with beta1 = beta2 = 0 and eps = 1e8, which is
`learning rate / eps` times the gradient; two updates' relative difference is the L2 norm of their
difference over the L2 norm of the second, over all parameters together.

Needs 2 GPUs, the TorchTitan env and the model in the HF cache; starts its own Ray instance.

Run on a GPU pod:
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_torchtitan_worker.py -s -v
"""
import math
import os
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

pytest.importorskip("torchtitan", reason="needs the TorchTitan training env")
import torch

from tests.datums import ce_datum
from tinkercloud.training.backends.torchtitan.backend import TorchtitanBackend
from tinkercloud.training.models.requests import AdamParams

if torch.cuda.device_count() < 2:
    pytest.skip("needs >= 2 GPUs", allow_module_level=True)

MODEL = "Qwen/Qwen3-0.6B-Base"
LENGTHS = (37, 64, 5, 80, 21, 300, 9, 1500)   # tokens of each datum: 2016 in all
TEXT = (
    "The training server receives a batch of token sequences from the client, computes the loss on each "
    "position, and returns the log-probability of every target token. After several such calls the client "
    "asks for one optimizer step, and the server applies the accumulated gradient to the weights. "
    "A checkpoint holds the weights and the state of the optimizer, so that a later run can continue "
    "from the same point. Paris is the capital of France, and Berlin is the capital of Germany. "
)
LR, EPS = 1e4, 1e8
UPDATE_STEP = dict(learning_rate=LR, beta1=0.0, beta2=0.0, eps=EPS, weight_decay=0.0)
REPEATS = 10
# Limits from the first 10 readings of each quantity, 2 ranks against 1 rank: the update differed by
# 0.26% to 0.39%; a step clipped at a tenth of its norm moved the weights by the clip norm to 5e-7 relative.
RANK_COUNT_LIMIT = 0.01
CLIP_LIMIT = 1e-4
# bfloat16 compute gives a datum one of two values by the token count of its rank's microbatch (read on
# 1 rank over 143 counts up to 3300: one value at 1 to 64 and 97 to 111 tokens, the other at 65 to 96 and
# from 112 up), and the rank count sets that count. Read over a request's tokens, 2 ranks against 1:
# mean 0 where both counts give the same value, 3.1e-2 and 3.6e-2 where they do not (largest token 0.183).
RANK_LOGPROB_LIMIT = 0.1


def probe_worker():
    """TorchtitanWorker with two reads for the tests. Defined inside a function: Ray pickles a locally
    defined class by value, so the actor process never imports this module."""
    from torch.distributed.tensor import DTensor

    from tinkercloud.training.backends.torchtitan.worker import TorchtitanWorker

    class Probe(TorchtitanWorker):
        def weights(self):
            """Every parameter whole (the gather is a collective); rank 0 returns them."""
            out = {}
            for name, p in self.model.named_parameters():
                whole = p.full_tensor() if isinstance(p, DTensor) else p
                if self.rank == 0:
                    out[name] = whole.detach().float().cpu()
            return out if self.rank == 0 else None

        def optimizer_state(self):
            """Every tensor of the optimizer's state whole, by its place in the state; rank 0 returns them."""
            out = {}

            def walk(prefix, node):
                if isinstance(node, dict):
                    for key in node:
                        walk(f"{prefix}/{key}", node[key])
                elif isinstance(node, (list, tuple)):
                    for i, item in enumerate(node):
                        walk(f"{prefix}/{i}", item)
                elif isinstance(node, torch.Tensor):
                    whole = node.full_tensor() if isinstance(node, DTensor) else node
                    if self.rank == 0:
                        out[prefix] = whole.detach().cpu()
                elif self.rank == 0:
                    out[prefix] = node

            walk("", self.engine.optim.optimizers.state_dict())
            return out if self.rank == 0 else None

    return Probe


def text_data():
    """The text, cut into data of LENGTHS; each position's target is the next token."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(snapshot_download(MODEL))(TEXT * 60)["input_ids"]
    generator = torch.Generator().manual_seed(54)
    data, start = [], 0
    for n in LENGTHS:
        piece = ids[start:start + n + 1]
        start += n + 1
        data.append(ce_datum(piece[:-1], piece[1:], torch.rand(n, generator=generator).tolist()))
    return data


def transformers_logprobs(data):
    """transformers' own model in bfloat16 on GPU 0, each datum alone; released before the ranks start."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    # Any: the type checker reads from_pretrained as returning the class, not an instance
    loaded: Any = AutoModelForCausalLM.from_pretrained(snapshot_download(MODEL), torch_dtype=torch.bfloat16)
    model = loaded.cuda().eval()
    out = []
    with torch.no_grad():
        for datum in data:
            tokens = torch.tensor(datum.model_input.tokens)[None].cuda()
            targets = torch.tensor(datum.loss_fn_inputs["target_tokens"].values, dtype=torch.long).cuda()
            logits = model(tokens).logits[0].float()
            out.append(torch.log_softmax(logits, -1).gather(-1, targets[:, None])[:, 0].cpu())
    del model
    torch.cuda.empty_cache()
    return out


def rank_count_requests(data):
    """Three requests: the text's 8 data, whose microbatches hold over 112 tokens on 1 rank and on 2;
    data 3 to 5 (106 tokens on 1 rank, 80 on each of 2) and a 50 and a 40 token datum (90, then 50),
    whose counts fall on the two sides."""
    tokens = list(data[5].model_input.tokens)
    short = [ce_datum(tokens[a:b], tokens[a + 1:b + 1]) for a, b in ((0, 50), (60, 100))]
    return {"the 8 data": data, "data 3 to 5": data[2:5], "50 and 40 tokens": short}


def logprobs(result):
    return [torch.tensor(o["logprobs"]["data"]) for o in result["loss_fn_outputs"]]


def relative(got, want):
    diff = math.sqrt(sum(float(((got[k] - want[k]).double() ** 2).sum()) for k in want))
    return diff / norm_of(want)


def norm_of(update):
    return math.sqrt(sum(float((v.double() ** 2).sum()) for v in update.values()))


def one_run(loop, monkeypatch, tmp, num_ranks, data, other_update):
    """Every reading of one rank count. `other_update` is the other rank count's update, when it ran first."""
    from tinkercloud.training.backends.torchtitan import worker as worker_mod

    go = loop.run_until_complete
    monkeypatch.setattr(worker_mod, "TorchtitanWorker", probe_worker())
    backend = TorchtitanBackend(overrides=dict(train_gpus=num_ranks, pass_tokens=4096))
    handle = go(backend.create_model(f"w{num_ranks}", "req", MODEL, num_ranks, optimizer="adamw"))
    read = {}
    try:
        def each(method):
            return go(handle.ranks._all([getattr(w, method).remote() for w in handle.ranks.ranks]))[0]

        def update_after(calls, clip=0.0):
            """From the saved start: a forward_backward per call, one update step. The update, the
            step's grad_norm, the calls' results."""
            go(backend.load_checkpoint(handle, tmp / "start", optimizer=True))
            results = [go(backend.forward_backward(handle, call, "cross_entropy")) for call in calls]
            step = go(backend.apply_optimizer_step(handle, AdamParams(grad_clip_norm=clip, **UPDATE_STEP)))
            after = each("weights")
            return {k: after[k] - start[k] for k in after}, step["grad_norm"], results

        forward = go(backend.forward(handle, data, "cross_entropy"))
        read["forward"] = logprobs(forward)
        read["forward_loss"] = forward["metrics"]["loss:sum"]
        read["requests"] = {name: logprobs(go(backend.forward(handle, request, "cross_entropy")))
                            for name, request in rank_count_requests(data).items()}
        (tmp / "start").mkdir()
        go(backend.save_checkpoint(handle, tmp / "start", step=0))
        start = each("weights")

        joined, norm, (result,) = update_after([data])
        read.update(update=joined, grad_norm=norm, update_norm=norm_of(joined), forward_backward=logprobs(result),
                    forward_backward_loss=result["metrics"]["loss:sum"])
        read["split"] = []
        for i in range(REPEATS):
            cut = 1 + i % (len(data) - 1)
            split, _, _ = update_after([data[:cut], data[cut:]])
            read["split"].append(relative(split, joined))
        read["clipped"] = []
        for _ in range(REPEATS):
            clipped, clipped_norm, _ = update_after([data], clip=norm / 10)
            read["clipped"].append((clipped_norm, norm_of(clipped) * EPS / LR))
        if other_update is not None:
            read["ranks"] = [relative(joined, other_update)]
            for _ in range(REPEATS - 1):
                again, _, _ = update_after([data])
                read["ranks"].append(relative(again, other_update))

        # the checkpoint round trip, with AdamW's own state: a step, a save, a step, the two loads
        go(backend.load_checkpoint(handle, tmp / "start", optimizer=True))
        adam = AdamParams(learning_rate=1e-4)
        go(backend.forward_backward(handle, data, "cross_entropy"))
        go(backend.apply_optimizer_step(handle, adam))
        (tmp / "one").mkdir()
        go(backend.save_checkpoint(handle, tmp / "one", step=1))
        saved_weights, saved_state = each("weights"), each("optimizer_state")
        go(backend.forward_backward(handle, data, "cross_entropy"))
        go(backend.apply_optimizer_step(handle, adam))
        later_weights, later_state = each("weights"), each("optimizer_state")
        go(backend.load_checkpoint(handle, tmp / "one", optimizer=False))
        read["weights_only"] = (each("weights"), each("optimizer_state"))
        go(backend.load_checkpoint(handle, tmp / "one", optimizer=True))
        read["with_optimizer"] = (each("weights"), each("optimizer_state"))
        read.update(saved=(saved_weights, saved_state), later=(later_weights, later_state))
    finally:
        go(backend.delete_model(handle))
    return read


@pytest.fixture(scope="module")
def runs(loop, tmp_path_factory):
    data = text_data()
    reference = transformers_logprobs(data)
    with pytest.MonkeyPatch.context() as monkeypatch:
        one = one_run(loop, monkeypatch, tmp_path_factory.mktemp("ranks1"), 1, data, None)
        two = one_run(loop, monkeypatch, tmp_path_factory.mktemp("ranks2"), 2, data, one["update"])
    return {"data": data, "reference": reference, 1: one, 2: two}


def gap(got, want):
    return torch.cat([(g.double() - w.double()).abs() for g, w in zip(got, want, strict=True)])


@pytest.mark.parametrize("num_ranks", (1, 2))
def test_logprobs_match_transformers_and_do_not_depend_on_the_call(runs, num_ranks):
    """Catches weights that did not load, a shifted target, and a pass whose log-probabilities
    change with gradient tracking."""
    run = runs[num_ranks]
    assert sum(len(lp) for lp in run["forward"]) >= 2000
    to_reference = gap(run["forward"], runs["reference"])
    to_backward = gap(run["forward"], run["forward_backward"])
    print(f"\nREAD ranks={num_ranks} logprobs vs transformers bfloat16: mean {float(to_reference.mean()):.3e} "
          f"p99 {float(to_reference.quantile(0.99)):.3e} max {float(to_reference.max()):.3e}; "
          f"forward vs forward_backward max {float(to_backward.max()):.3e}")
    assert float(to_reference.mean()) <= 0.02
    assert float(to_backward.max()) <= 1e-6


def test_the_rank_count_moves_logprobs_by_no_more_than_bfloat16_compute_does(runs):
    """Catches a datum that comes back with another datum's values, or beside padding it attends to,
    on 2 ranks: either moves a request's mean far past what the two bfloat16 values differ by."""
    for name, one in runs[1]["requests"].items():
        moved = gap(runs[2]["requests"][name], one)
        print(f"\nREAD logprobs of {name}, 2 ranks vs 1 rank: mean {float(moved.mean()):.3e} max {float(moved.max()):.3e}")
        assert float(moved.mean()) <= RANK_LOGPROB_LIMIT, name


@pytest.mark.parametrize("num_ranks", (1, 2))
def test_loss_is_the_weighted_sum_of_the_returned_logprobs(runs, num_ranks):
    """Catches a loss divided by a count, and one that is not the quantity the request can check."""
    run = runs[num_ranks]
    for kind in ("forward", "forward_backward"):
        want = -sum(float((torch.tensor(d.loss_fn_inputs["weights"].values).double() * lp.double()).sum())
                    for d, lp in zip(runs["data"], run[kind], strict=True))
        print(f"\nREAD ranks={num_ranks} {kind} loss:sum {run[kind + '_loss']:.6f} vs -sum(weights*logprobs) {want:.6f}")
        assert run[kind + "_loss"] == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("num_ranks", (1, 2))
def test_gradients_add_over_calls(runs, num_ranks):
    """Catches a second forward_backward that replaces the first one's gradient (the engine zeroes
    its gradients when a call starts)."""
    readings = runs[num_ranks]["split"]
    print(f"\nREAD ranks={num_ranks} update, two calls vs one: " + " ".join(f"{r:.4%}" for r in readings))
    assert len(readings) == REPEATS and max(readings) <= 0.02


def test_the_update_does_not_depend_on_the_rank_count(runs):
    """Catches a gradient scaled by the rank count, and a rank whose data did not reach the gradient."""
    readings = runs[2]["ranks"]
    print("\nREAD update, 2 ranks vs 1 rank: " + " ".join(f"{r:.4%}" for r in readings))
    assert len(readings) == REPEATS and max(readings) <= RANK_COUNT_LIMIT


@pytest.mark.parametrize("num_ranks", (1, 2))
def test_grad_norm_is_the_norm_before_the_clip_and_the_step_uses_the_requests_values(runs, num_ranks):
    """Catches a step taken with the engine's own learning rate, betas, eps or clip (1.0), and a
    grad_norm reported after the clip."""
    run = runs[num_ranks]
    unclipped = run["update_norm"] * EPS / LR
    print(f"\nREAD ranks={num_ranks} grad_norm {run['grad_norm']:.4f} vs update norm * eps / lr {unclipped:.4f}")
    assert run["grad_norm"] == pytest.approx(unclipped, rel=1e-4)
    clip = run["grad_norm"] / 10
    print(f"READ ranks={num_ranks} clip at {clip:.4f}: (grad_norm, update norm * eps / lr) "
          + " ".join(f"({n:.4f}, {u:.4f})" for n, u in run["clipped"]))
    for clipped_norm, clipped_update in run["clipped"]:
        assert clipped_norm == pytest.approx(run["grad_norm"], rel=0.01)
        assert clipped_update == pytest.approx(clip, rel=CLIP_LIMIT)


def same(got, want):
    assert got.keys() == want.keys()
    return all(torch.equal(got[k], want[k]) if isinstance(want[k], torch.Tensor) else got[k] == want[k] for k in want)


@pytest.mark.parametrize("num_ranks", (1, 2))
def test_a_checkpoint_restores_the_weights_and_the_optimizer_only_when_asked(runs, num_ranks):
    """Catches a load that restores nothing, and a weights-only load that also takes the saved
    AdamW state (the run would then follow the old run's moments)."""
    run = runs[num_ranks]
    saved_weights, saved_state = run["saved"]
    later_weights, later_state = run["later"]
    assert not same(later_weights, saved_weights) and not same(later_state, saved_state), "the second step changed nothing"
    weights, state = run["weights_only"]
    assert same(weights, saved_weights)
    assert same(state, later_state), "a weights-only load changed the optimizer's state"
    weights, state = run["with_optimizer"]
    assert same(weights, saved_weights) and same(state, saved_state)
