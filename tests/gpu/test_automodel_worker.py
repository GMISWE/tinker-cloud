"""AutomodelWorker on real GPUs (Qwen2.5-0.5B-Instruct, LoRA rank 8).

Needs >= 4 GPUs, the Automodel training env and the model in the HF cache;
starts its own Ray instance. Skipped elsewhere.

Run on a GPU pod (about 7 minutes for the 6 tests):
  KX_TIMEOUT=1700 scripts/pod_pytest.sh <pod> tests/gpu/test_automodel_worker.py -v

When extending: a worker subclass defined at this module's top level fails to
import inside the Ray actor process; define it inside a function so it is
pickled by value. An fp32-compute variant needs attn_implementation="sdpa";
FlashAttention takes only fp16/bf16.
"""

import pytest

pytest.importorskip("nemo_automodel", reason="needs the Automodel training env")
import torch

if torch.cuda.device_count() < 4:
    pytest.skip("needs >= 4 GPUs", allow_module_level=True)

from tinkercloud.training.backends.automodel.adapter import OPTIMIZER_DIRNAME, OPTIMIZER_FILES, peft_key
from tinkercloud.training.backends.automodel.config import AutomodelConfig
from tinkercloud.training.backends.automodel.converter import coalesce, convert_request, row_sums
from tinkercloud.training.checkpoints import interchange as ci
from tinkercloud.training.backends.automodel.lora import LoraSpec, lora_spec
from tinkercloud.training.backends.automodel.worker import AutomodelWorker
from tinkercloud.training.backends.automodel.errors import NonFiniteGradNorm
from tinkercloud.training.models.requests import AdamParams, LoraConfig
from tests.datums import random_ce_datum
from tests.gpu.automodel_group import Group

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA: LoraSpec = lora_spec(LoraConfig(rank=8, alpha=16), "adamw")
SEED = 1234


def group(n, micro_batch_rows, tenants=None) -> Group:
    """n ranks on MODEL with the tenants {name: seed} or {name: (seed, LoraSpec)}
    added in order (the last one is live); one tenant "t" with LORA by default."""
    config = AutomodelConfig(train_gpus=n, max_loras=1, max_lora_rank=8, max_cpu_loras=1,
                             micro_batch_rows=micro_batch_rows, activation_checkpointing=False)
    specs = {name: spec if isinstance(spec, tuple) else (spec, LORA) for name, spec in ({"t": SEED} if tenants is None else tenants).items()}
    return Group(MODEL, LORA, config, specs)


def requests():
    g = torch.Generator().manual_seed(0)
    x = convert_request([random_ce_datum(g, n) for n in (37, 64, 5)], "cross_entropy")
    y = convert_request([random_ce_datum(g, n) for n in (80, 21, 50, 9, 33)], "cross_entropy")
    return x, y


ADAM = AdamParams(learning_rate=1e-3, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=0.0)
# beta1 = beta2 = 0 and eps >> |g| make AdamW's update lr * g / eps: linear in
# the (clipped) grad.
LINEAR_KW = dict(beta1=0.0, beta2=0.0, eps=1e8, weight_decay=0.0, learning_rate=1e1)
LINEAR = AdamParams(**LINEAR_KW, grad_clip_norm=0.0)


def test_rank_count_micro_batching_and_coalescing_are_exact():
    """2 ranks, 2-row micro-batches, X and Y as two passes  ==  4 ranks,
    1-row micro-batches, X and Y coalesced: same init, losses, grad norms and
    LoRA updates over two optimizer steps. The steps use LINEAR (update
    proportional to the grad): real Adam's first update is lr * sign(g), and
    bf16 noise flips the sign of near-zero grads between the two runs."""
    x, y = requests()
    runs = {}
    for name, n, mbr, passes in (("a", 2, 2, [[x], [y]]), ("b", 4, 1, [[x, y]])):
        grp = group(n, mbr)
        try:
            init = grp.lora("t")
            losses, norms = [], []
            for _ in range(2):
                step_losses = []
                for reqs in passes:
                    batch = coalesce(reqs, n)
                    step_losses += row_sums(batch, grp.fwd_bwd("t", batch)["row_loss"])
                losses.append(step_losses)
                norms.append(grp.optim("t", LINEAR))
            runs[name] = (grp.trainable, init, losses, norms, grp.lora("t"))
        finally:
            grp.kill()
    (ta, ia, la, na, fa), (tb, ib, lb, nb, fb) = runs["a"], runs["b"]
    assert ta == tb > 0
    assert ia.keys() == ib.keys()
    for k in ia:
        torch.testing.assert_close(ia[k], ib[k], rtol=0, atol=0)
    torch.testing.assert_close(torch.tensor(la), torch.tensor(lb), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(torch.tensor(na), torch.tensor(nb), rtol=2e-2, atol=0)
    assert na[0] > 0
    ua = torch.cat([(fa[k] - ia[k]).flatten() for k in ia])
    ub = torch.cat([(fb[k] - ib[k]).flatten() for k in ia])
    assert ua.norm() > 0
    assert ((ua - ub).norm() / ua.norm()).item() < 2e-2


def test_loss_matches_unsharded_hf_reference_at_init():
    """At init B = 0, so the adapted model is the base model: the group's
    per-row CE sum equals an unsharded HF forward's."""
    from transformers import AutoModelForCausalLM

    x, _ = requests()
    batch = coalesce([x], 2)
    grp = group(2, 2)
    try:
        got = grp.fwd_bwd("t", batch, method="forward")
    finally:
        grp.kill()
    ref_model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        for i in range(len(x.tokens)):
            ids = x.tokens[i].cuda()[None]
            lp = torch.log_softmax(ref_model(input_ids=ids).logits.float(), -1)[0]
            lp = lp.gather(-1, x.inputs["target_tokens"][i].cuda()[:, None]).squeeze(-1)
            want = -(x.inputs["weights"][i].cuda() * lp).sum().item()
            assert got["row_loss"][i].item() == pytest.approx(want, rel=2e-2)
    del ref_model


def test_nonfinite_grad_norm_is_refused():
    """Refused on every rank, grads zeroed, LoRA unchanged; the group then
    trains on."""
    x, _ = requests()
    batch = coalesce([x], 2)
    grp = group(2, 2)
    try:
        before = grp.lora("t")
        grp.fwd_bwd("t", with_weight(batch, 3e38))
        with pytest.raises(NonFiniteGradNorm):
            grp.optim("t", ADAM)
        after = grp.lora("t")
        for k in before:
            assert torch.equal(before[k], after[k])
        assert grp.optim("t", ADAM) == 0.0  # the grads were zeroed: nothing left to step on
        grp.fwd_bwd("t", batch)
        assert grp.optim("t", ADAM) > 0  # the group still trains after a refusal
    finally:
        grp.kill()


def test_clip_scales_the_update():
    """Two fresh groups from the same init, one step each on the same batch:
    unclipped vs clipped at a tenth of the norm. A group's computation is
    deterministic, so both see the same grad, and under LINEAR the clipped
    B update is exactly a tenth. One group taking both steps would not do:
    the first step moves the state, and the second grad differs from it by
    up to ~1% under bf16 compute, at any step size."""
    x, _ = requests()
    batch = coalesce([x], 2)
    deltas, norms = [], []
    for clip_of in (None, 0.1):
        grp = group(2, 2)
        try:
            s0 = grp.lora("t")
            grp.fwd_bwd("t", batch)
            clip = 0.0 if clip_of is None else norms[0] * clip_of
            norms.append(grp.optim("t", AdamParams(**LINEAR_KW, grad_clip_norm=clip)))
            s1 = grp.lora("t")
        finally:
            grp.kill()
        b_names = [k for k in s0 if ".lora_B." in k]
        deltas.append(torch.cat([(s1[k] - s0[k]).flatten() for k in b_names]))
    assert norms[0] > 0
    assert norms[1] == norms[0]  # the reported norm is before clipping
    torch.testing.assert_close(deltas[1], deltas[0] * 0.1, rtol=1e-4, atol=0)


def test_one_rank_group_runs():
    """Automodel leaves a 1-rank model without FSDP2 (no mixed-precision policy)."""
    x, _ = requests()
    batch = coalesce([x], 1)
    grp = group(1, 2)
    try:
        out = grp.fwd_bwd("t", batch)
        assert torch.isfinite(out["row_loss"]).all()
        assert grp.optim("t", ADAM) > 0
    finally:
        grp.kill()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="bug: a 1-rank group (no FSDP2) holds bf16 LoRA params although "
                   "setup asks for lora_dtype=float32; 2 ranks hold float32. The fix removes this marker")
def test_lora_parameters_train_in_float32():
    """setup() builds the adapter with lora_dtype=float32: bf16 factors would round away
    small AdamW updates. Reads the live parameters (lora_state casts to fp32 itself)."""
    class Probe(AutomodelWorker):   # defined in the test: see Group's docstring
        def lora_dtypes(self):
            return sorted({str(p.dtype) for _, p in self.lora_params})

    seen = {}
    for n in (1, 2):
        config = AutomodelConfig(train_gpus=n, max_loras=1, max_lora_rank=8, max_cpu_loras=1, micro_batch_rows=2,
                                 activation_checkpointing=False)
        grp = Group(MODEL, LORA, config, {}, Probe)
        try:
            seen[n] = grp.each("lora_dtypes")
        finally:
            grp.kill()
    assert all(d == ["torch.float32"] for ds in seen.values() for d in ds), seen


def with_weight(batch, w):
    """The same batch with every CE weight set to w where it was nonzero."""
    from dataclasses import replace
    weights = batch.inputs["weights"]
    return replace(batch, inputs={**batch.inputs, "weights": torch.where(weights != 0, torch.full_like(weights, w), weights)})


def test_checkpoint_round_trip_restores_weights_and_optimizer(tmp_path):
    """save_state after one step; a fresh group that loads weights and
    optimizer reproduces the weights exactly and the next step to 1e-6; one
    that loads weights only takes a different next step (fresh Adam moments)."""
    from safetensors.torch import load_file

    x, _ = requests()
    batch = coalesce([x], 2)
    root = tmp_path / "ckpt"
    grp = group(2, 2)
    try:
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)
        grp.each("save_state", "t", str(root))
        s1 = grp.lora("t")
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)
        s2 = grp.lora("t")                     # the uninterrupted second step
    finally:
        grp.kill()
    adapter = ci.find_hf_adapter(str(root))
    assert adapter is not None
    saved = load_file(f"{adapter}/{ci.ADAPTER_WEIGHTS_FILE}")
    assert set(saved) == {peft_key(k) for k in s1}
    assert all(saved[peft_key(k)].dtype == torch.float32 and torch.equal(saved[peft_key(k)], s1[k]) for k in s1)
    assert (root / OPTIMIZER_DIRNAME / OPTIMIZER_FILES["adamw"]).is_file()

    grp = group(2, 2)
    try:
        grp.each("load_state", "t", adapter, str(root / OPTIMIZER_DIRNAME))
        r1 = grp.lora("t")
        assert all(torch.equal(r1[k], s1[k]) for k in s1)
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)
        r2 = grp.lora("t")
    finally:
        grp.kill()
    for k in s2:
        torch.testing.assert_close(r2[k], s2[k], atol=1e-6, rtol=0)

    grp = group(2, 2)
    try:
        grp.each("load_state", "t", adapter, None)
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)
        w2 = grp.lora("t")
    finally:
        grp.kill()
    b_names = [k for k in s2 if ".lora_B." in k]
    assert any(not torch.allclose(w2[k], s2[k], atol=1e-6, rtol=0) for k in b_names)


# --- tenants of one group (the adapter store) --------------------------------

def equal_states(a, b):
    assert a.keys() == b.keys()
    return all(torch.equal(a[k], b[k]) for k in a)


def test_tenant_init_is_per_seed_and_equals_the_solo_init():
    """Two tenants with different seeds start from different A matrices, and
    each starts from exactly what a solo group with its seed builds."""
    solo = group(2, 2, {"a": 1})
    try:
        ia = solo.lora("a")
    finally:
        solo.kill()
    solo = group(2, 2, {"b": 2})
    try:
        ib = solo.lora("b")
    finally:
        solo.kill()
    shared = group(2, 2, {"a": 1, "b": 2})   # b is live, a waits in its slot
    try:
        sa, sb = shared.lora("a"), shared.lora("b")
    finally:
        shared.kill()
    assert equal_states(sa, ia) and equal_states(sb, ib)
    a_names = [k for k in ia if ".lora_A." in k]
    assert all(not torch.equal(ia[k], ib[k]) for k in a_names)


def test_tenant_interleaved_passes_equal_the_solo_run_and_leave_the_other_untouched(tmp_path):
    """fwd_bwd(A), fwd_bwd(B), fwd_bwd(A), optim(A) is A's solo
    fwd_bwd, fwd_bwd, optim exactly; B's weights and optimizer state are as
    they were, its grads wait in its slot, and its first step is its solo one."""
    from safetensors.torch import load_file

    x, y = requests()
    bx, by = coalesce([x], 2), coalesce([y], 2)
    solo = group(2, 2, {"a": 1})
    try:
        solo.fwd_bwd("a", bx)
        solo.fwd_bwd("a", by)
        norm_a = solo.optim("a", ADAM)
        weights_a = solo.lora("a")
    finally:
        solo.kill()
    solo = group(2, 2, {"b": 2})
    try:
        solo.fwd_bwd("b", bx)
        norm_b = solo.optim("b", ADAM)
    finally:
        solo.kill()

    shared = group(2, 2, {"a": 1, "b": 2})
    try:
        init_b = shared.lora("b")
        shared.fwd_bwd("a", bx)
        shared.fwd_bwd("b", bx)
        shared.fwd_bwd("a", by)
        assert shared.optim("a", ADAM) == norm_a
        assert equal_states(shared.lora("a"), weights_a)
        shared.each("save_state", "b", str(tmp_path / "b"))
        saved = load_file(str(tmp_path / "b" / ci.HF_ADAPTER_DIRNAME / ci.ADAPTER_WEIGHTS_FILE))
        assert all(torch.equal(saved[peft_key(k)], init_b[k]) for k in init_b)
        assert load_file(str(tmp_path / "b" / OPTIMIZER_DIRNAME / OPTIMIZER_FILES["adamw"])) == {}, "b has not stepped"
        assert shared.optim("b", ADAM) == norm_b
    finally:
        shared.kill()


def test_tenant_dropout_is_the_tenants_not_the_groups():
    """b (dropout 0.5) shares a's group (dropout 0): after one step of b (B
    is zero at init, so the LoRA branch dropout drops is zero until then),
    two train passes of b on one batch score differently, two of a score
    the same, and b's eval forwards score the same (no dropout in eval)."""
    from dataclasses import replace

    x, _ = requests()
    bx = coalesce([x], 2)
    shared = group(2, 2, {"a": 1, "b": (2, replace(LORA, dropout=0.5))})
    try:
        shared.fwd_bwd("b", bx)
        shared.optim("b", ADAM)
        b1 = shared.fwd_bwd("b", bx)["row_loss"]
        b2 = shared.fwd_bwd("b", bx)["row_loss"]
        assert not torch.equal(b1, b2), "b trains with its dropout"
        a1 = shared.fwd_bwd("a", bx)["row_loss"]
        a2 = shared.fwd_bwd("a", bx)["row_loss"]
        assert torch.equal(a1, a2), "a trains without dropout, after b"
        e1 = shared.fwd_bwd("b", bx, method="forward")["row_loss"]
        e2 = shared.fwd_bwd("b", bx, method="forward")["row_loss"]
        assert torch.equal(e1, e2), "eval has no dropout"
    finally:
        shared.kill()


def test_tenant_eval_forward_in_between_leaves_the_step_and_the_scores_solo():
    """After a step of A: forward(B), forward(A) scores A's weights, not the
    copies B's forward left unsharded; fwd_bwd(A), forward(B), optim(A)
    reports A's solo grad norm. (A must have stepped: at init B = 0 and every
    tenant scores as the base model.)"""
    x, _ = requests()
    bx = coalesce([x], 2)
    solo = group(2, 2, {"a": 1})
    try:
        solo.fwd_bwd("a", bx)
        norm_1 = solo.optim("a", ADAM)
        scores_a = solo.fwd_bwd("a", bx, method="forward")["row_loss"]
        solo.fwd_bwd("a", bx)
        norm_2 = solo.optim("a", ADAM)
    finally:
        solo.kill()
    shared = group(2, 2, {"a": 1, "b": 2})
    try:
        shared.fwd_bwd("a", bx)
        assert shared.optim("a", ADAM) == norm_1
        scores_b = shared.fwd_bwd("b", bx, method="forward")["row_loss"]
        assert not torch.equal(scores_b, scores_a), "b is at init, a has stepped"
        assert torch.equal(shared.fwd_bwd("a", bx, method="forward")["row_loss"], scores_a)
        shared.fwd_bwd("a", bx)
        shared.fwd_bwd("b", bx, method="forward")
        assert shared.optim("a", ADAM) == norm_2
    finally:
        shared.kill()


def test_tenant_export_and_save_read_the_slot_without_swap(tmp_path):
    """With A live, export_adapter(B) and save_state(B) write B's weights and
    leave A live: A's next pass swaps nothing, B's next op does."""
    from safetensors.torch import load_file

    x, _ = requests()
    bx = coalesce([x], 2)
    shared = group(2, 2, {"a": 1, "b": 2})   # b live
    try:
        shared.fwd_bwd("a", bx)
        assert shared.last_swap > 0, "a came from its slot"
        shared.each("export_adapter", "b", str(tmp_path / "export"))
        shared.each("save_state", "b", str(tmp_path / "save"))
        weights_b = shared.lora("b")
        for path in (tmp_path / "export", tmp_path / "save" / ci.HF_ADAPTER_DIRNAME):
            written = load_file(str(path / ci.ADAPTER_WEIGHTS_FILE))
            assert all(torch.equal(written[peft_key(k)], weights_b[k]) for k in weights_b)
        shared.fwd_bwd("a", bx)
        assert shared.last_swap == 0, "a stayed live through b's export and save"
        shared.optim("b", ADAM)
        assert shared.last_swap > 0
    finally:
        shared.kill()


# --- the dimuon family: dion.Muon per LoRA factor; one group holds both families ----

import dataclasses  # noqa: E402
import math  # noqa: E402

from tinkercloud.training.backends.automodel.errors import StateMismatch  # noqa: E402
from tinkercloud.training.models.requests import DimuonParams  # noqa: E402

LORA_DIMUON = dataclasses.replace(LORA, optimizer="dimuon")
DIMUON = DimuonParams(learning_rate=1.5e-3)


def test_dimuon_steps_lower_the_loss_and_keep_momentum_state():
    """20 Muon steps on one batch: every loss finite, the last below the first;
    the state is one `momentum` per LoRA parameter, no Adam moment."""
    x, _ = requests()
    batch = coalesce([x], 2)
    grp = group(2, 2, {"t": (SEED, LORA_DIMUON)})
    try:
        losses = []
        for _ in range(20):
            losses.append(sum(row_sums(batch, grp.fwd_bwd("t", batch)["row_loss"])))
            assert grp.optim("t", DIMUON) > 0
        family, state = grp.optimizer_state("t")
        names = set(grp.lora("t"))
    finally:
        grp.kill()
    assert all(math.isfinite(v) for v in losses), losses
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    assert family == "dimuon"
    assert set(state) == {peft_key(n) for n in names}
    assert all(set(st) == {"momentum"} for st in state.values())


def test_dimuon_checkpoint_round_trip_and_family_mismatch(tmp_path):
    """save_state after one Muon step writes optimizer/dimuon.safetensors with
    exactly the momentum keys; a fresh Muon tenant that loads it reproduces the
    weights and momentum exactly and, in the same group, the next step exactly
    and a fresh group (another process) reproduces it exactly too (the worker
    primes dion's compiled kernels at setup, worker._prime_muon); an AdamW
    tenant refuses the file, and a Muon tenant refuses an AdamW file."""
    from safetensors.torch import load_file

    x, _ = requests()
    batch = coalesce([x], 2)
    root = tmp_path / "ckpt"
    grp = group(2, 2, {"t": (SEED, LORA_DIMUON)})
    try:
        grp.fwd_bwd("t", batch)
        grp.optim("t", DIMUON)
        grp.each("save_state", "t", str(root))
        s1 = grp.lora("t")
        grp.fwd_bwd("t", batch)
        grp.optim("t", DIMUON)
        s2 = grp.lora("t")                     # the uninterrupted second step
        adapter = ci.find_hf_adapter(str(root))
        assert adapter is not None
        opt_dir = root / OPTIMIZER_DIRNAME
        assert sorted(p.name for p in opt_dir.iterdir()) == [OPTIMIZER_FILES["dimuon"]]
        saved = load_file(str(opt_dir / OPTIMIZER_FILES["dimuon"]))
        assert set(saved) == {f"{peft_key(k)}.momentum" for k in s1}
        # a fresh tenant of the same group loads the checkpoint and takes the same step
        grp.each("add_tenant", "u", LORA_DIMUON, SEED + 1)
        grp.each("load_state", "u", adapter, str(opt_dir))
        u1 = grp.lora("u")
        assert all(torch.equal(u1[k], s1[k]) for k in s1)
        _, state = grp.optimizer_state("u")
        assert all(torch.equal(state[peft_key(k)]["momentum"], saved[f"{peft_key(k)}.momentum"]) for k in s1)
        grp.fwd_bwd("u", batch)
        grp.optim("u", DIMUON)
        assert equal_states(grp.lora("u"), s2)
    finally:
        grp.kill()

    grp = group(2, 2, {"t": (SEED, LORA_DIMUON)})   # a fresh group: another process, maybe other GPUs
    try:
        grp.each("load_state", "t", adapter, str(opt_dir))
        assert equal_states(grp.lora("t"), s1)
        grp.fwd_bwd("t", batch)
        grp.optim("t", DIMUON)
        r2 = grp.lora("t")
    finally:
        grp.kill()
    assert equal_states(r2, s2)

    grp = group(2, 2, {"a": SEED})          # an AdamW tenant
    try:
        with pytest.raises(StateMismatch, match="dimuon.*adamw"):
            grp.each("load_state", "a", adapter, str(opt_dir))
        grp.fwd_bwd("a", batch)
        grp.optim("a", ADAM)
        grp.each("save_state", "a", str(tmp_path / "adamw"))
    finally:
        grp.kill()
    grp = group(2, 2, {"t": (SEED, LORA_DIMUON)})
    try:
        with pytest.raises(StateMismatch, match="adamw.*dimuon"):
            grp.each("load_state", "t", adapter, str(tmp_path / "adamw" / OPTIMIZER_DIRNAME))
    finally:
        grp.kill()


def test_a_checkpoint_of_other_shapes_is_refused_before_anything_is_copied(tmp_path):
    """A checkpoint with this model's keys and another model's shapes (its last LoRA
    parameter one column wider; an adapter of another base model has this model's keys when
    its modules are named alike) is refused with StateMismatch on every rank: the tenant keeps
    the weights it had, and both tenants of the group train on. The same for optimizer state
    one column wider. Before the shape check the adapter's copy raised at the last parameter,
    after every other one had taken the checkpoint's values, and the backend released the
    group; the optimizer state was taken as it came, for the next step to fail on."""
    from safetensors.torch import load_file, save_file

    def wider(t):
        return torch.cat([t, torch.zeros_like(t[..., :1])], dim=-1)

    x, _ = requests()
    batch = coalesce([x], 2)
    root = tmp_path / "ckpt"
    grp = group(2, 2, {"a": SEED + 1, "t": SEED})
    try:
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)
        grp.each("save_state", "t", str(root))
        grp.fwd_bwd("t", batch)
        grp.optim("t", ADAM)   # the weights move on from the checkpoint's: a partial copy would show
        before = grp.lora("t")
        last = peft_key(list(before)[-1])   # the parameter load_state copies last
        adapter = ci.find_hf_adapter(str(root))
        assert adapter is not None
        weights = load_file(f"{adapter}/{ci.ADAPTER_WEIGHTS_FILE}")
        weights[last] = wider(weights[last])
        (tmp_path / "wide").mkdir()
        save_file(weights, str(tmp_path / "wide" / ci.ADAPTER_WEIGHTS_FILE))
        with pytest.raises(StateMismatch, match=f"{last}: shape"):
            grp.each("load_state", "t", str(tmp_path / "wide"), None)
        assert equal_states(grp.lora("t"), before)
        state = load_file(str(root / OPTIMIZER_DIRNAME / OPTIMIZER_FILES["adamw"]))
        state[f"{last}.exp_avg"] = wider(state[f"{last}.exp_avg"])
        (tmp_path / "wide_optimizer").mkdir()
        save_file(state, str(tmp_path / "wide_optimizer" / OPTIMIZER_FILES["adamw"]))
        with pytest.raises(StateMismatch, match=f"{last}.exp_avg: shape"):
            grp.each("load_state", "t", adapter, str(tmp_path / "wide_optimizer"))
        assert equal_states(grp.lora("t"), before)
        for tenant in ("t", "a"):
            grp.fwd_bwd(tenant, batch)
            grp.optim(tenant, ADAM)
    finally:
        grp.kill()


def test_adamw_and_dimuon_tenants_share_a_group_and_step_as_solo():
    """One group, tenant a on AdamW and tenant b on Muon: each steps with its
    own family and lands exactly where its solo run does."""
    x, y = requests()
    bx, by = coalesce([x], 2), coalesce([y], 2)
    solo = group(2, 2, {"a": 1})
    try:
        solo.fwd_bwd("a", bx)
        norm_a = solo.optim("a", ADAM)
        weights_a = solo.lora("a")
    finally:
        solo.kill()
    solo = group(2, 2, {"b": (2, LORA_DIMUON)})
    try:
        solo.fwd_bwd("b", by)
        norm_b = solo.optim("b", DIMUON)
        weights_b = solo.lora("b")
    finally:
        solo.kill()

    shared = group(2, 2, {"a": 1, "b": (2, LORA_DIMUON)})
    try:
        shared.fwd_bwd("a", bx)
        shared.fwd_bwd("b", by)
        assert shared.optim("a", ADAM) == norm_a
        assert equal_states(shared.lora("a"), weights_a)
        assert shared.optim("b", DIMUON) == norm_b
        assert equal_states(shared.lora("b"), weights_b)
        # a second round: the states swapped through the slots keep each family's own
        shared.fwd_bwd("a", bx)
        shared.fwd_bwd("b", by)
        fam_a, st_a = shared.optimizer_state("a")
        fam_b, st_b = shared.optimizer_state("b")
        assert (fam_a, fam_b) == ("adamw", "dimuon")
        assert all(set(st) == {"exp_avg", "exp_avg_sq", "step"} for st in st_a.values())
        assert all(set(st) == {"momentum"} for st in st_b.values())
    finally:
        shared.kill()
