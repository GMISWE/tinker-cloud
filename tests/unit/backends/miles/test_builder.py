"""The miles argument builder: the CLI it hands miles' parse_args.

The DP gradient reduction must match the optimizer that consumes it, so the builder never pins use_distributed_optimizer.
The pack length must clear the kernel's batch-invariance threshold. create_model(resume_from) is a weights-only load
(--load with --no-load-optim / --no-load-rng / --finetune); --save is the model's own native area. Parallel-config keys
are required, never defaulted. A LoRA's Megatron targets come from train_attn / train_mlp, and one that trains neither
is refused."""
import inspect
import re
from argparse import Namespace

import pytest
import tinker.types as tinker_types

from tinkercloud.training.backends.miles import builder
from tinkercloud.training.models.requests import LoraConfig

from .model_shapes import QWEN25_05B


@pytest.fixture(scope="module")
def builder_src():
    return inspect.getsource(builder)


def test_builder_does_not_pin_use_distributed_optimizer(builder_src):
    hits = re.findall(r"^\s*args\.use_distributed_optimizer\s*=.*$",
                      builder_src, flags=re.MULTILINE)
    assert not hits, (
        "the builder assigns use_distributed_optimizer:\n  "
        + "\n  ".join(h.strip() for h in hits)
        + "\nThe engine derives this flag for the DDP config separately, so a "
          "second derivation here can disagree with it -- and when it does, DDP "
          "reduce-scatters gradients for an optimizer that needs an all-reduce "
          "and every rank steps with a partly unreduced gradient."
    )


def test_builder_does_not_pass_the_flag_on_the_cli(builder_src):
    # The CLI is the other way the service could pin it, and it reaches the
    # actors (unlike post-parse args.X), so it would be just as wrong.
    assert "--use-distributed-optimizer" not in builder_src
    assert "--no-use-distributed-optimizer" not in builder_src


def test_client_seed_rides_the_cli(builder_src):
    # LoraConfig.seed was accepted by the API and read by nobody. Megatron's own
    # default is 1234, so miles was reproducible by accident while ignoring
    # whatever the client declared. specs/014-gate-suite §THE nemo_rl PEER PROBE.
    assert "'--seed'" in builder_src, "the client's seed must reach the engine"
    assert "lora_config or {}).get('seed')" in builder_src, (
        "--seed must carry the client's declared value, not a constant"
    )


FC2_BATCH_INVARIANCE_THRESHOLD = 352


def _build(builder_mod):
    """The CLI list the builder hands miles' parse_args, for a small model."""
    return builder_mod.MilesArgumentBuilder(
        default_save_dir="/tmp/ckpt"
    )._build_minimal_args(
        hf_model_path="/tmp/model",
        model_config=QWEN25_05B,
        tp_size=1,
        pp_size=1,
        cp_size=1,
        megatron_checkpoint_path="/tmp/mcore",
    )


@pytest.fixture(scope="module")
def cli():
    return _build(builder)


def _flag_value(cli, name):
    """The value following `name`, or None if the flag is absent."""
    return cli[cli.index(name) + 1] if name in cli else None


def test_pad_multiplier_is_on_the_cli(cli):
    # Not a post-parse args.X assignment: those never reach the Ray actors,
    # which is how the AdamParams and checkpoint_path defects happened.
    assert "--data-pad-size-multiplier" in cli


def test_pad_multiplier_clears_the_fc2_threshold(cli):
    value = int(_flag_value(cli, "--data-pad-size-multiplier"))
    assert value > FC2_BATCH_INVARIANCE_THRESHOLD, (
        f"pack lengths are multiples of {value}, so a call can pack to {value} "
        f"-- at or below the {FC2_BATCH_INVARIANCE_THRESHOLD}-token switch "
        f"point of linear_fc2, which makes the gradient depend on how the "
        f"client segmented its round"
    )


def test_pad_multiplier_divides_the_dynamic_budget(cli):
    # max_tokens_per_gpu floors at 8192. A multiplier that divides it adds no
    # padding at all to production-sized packs; one that does not taxes every
    # full microbatch.
    value = int(_flag_value(cli, "--data-pad-size-multiplier"))
    assert 8192 % value == 0, f"{value} does not divide the 8192-token budget"


def test_pad_multiplier_is_overridable(monkeypatch):
    monkeypatch.setenv("SLIME_DATA_PAD_MULT", "1024")
    cli = _build(builder)
    assert _flag_value(cli, "--data-pad-size-multiplier") == "1024"


def test_the_boot_optimizer_is_the_sdks_contract_on_the_cli(cli):
    # Catches a CLI that carries none of the optimizer. A step sets miles' learning rate only, so the actors would
    # clip every step at the parse default 1.0, where the SDK's default asks for no clipping, and run a beta2 that is
    # not the SDK's. eps is the cookbook's 1e-8, not the SDK's 1e-12 (config.BOOT_ADAM_EPS).
    sdk = tinker_types.AdamParams()
    flags = ("--clip-grad", "--adam-beta1", "--adam-beta2", "--adam-eps")
    boot = {flag: _flag_value(cli, flag) for flag in flags}
    assert {flag: value and float(value) for flag, value in boot.items()} == {
        "--clip-grad": sdk.grad_clip_norm, "--adam-beta1": sdk.beta1, "--adam-beta2": sdk.beta2, "--adam-eps": 1e-8,
    }


def test_the_boot_clip_is_overridable(monkeypatch):
    # Catches a deployment that cannot boot the clip its clients send (the cookbook's SDK reference for agents uses 1.0).
    monkeypatch.setenv("SLIME_CLIP_GRAD", "1.0")
    assert _flag_value(_build(builder), "--clip-grad") == "1.0"


def test_no_optimizer_arg_is_set_after_parsing(builder_src):
    # Catches a post-parse optimizer arg: it never reaches the actors, but the server's handle.args keeps it, so the
    # step check would compare a client's AdamParams with values the actors do not run.
    hits = re.findall(r"^\s*args\.(?:adam_beta1|adam_beta2|adam_eps|clip_grad)\s*=.*$", builder_src, flags=re.MULTILINE)
    assert not hits, "the builder sets optimizer args after parsing:\n  " + "\n  ".join(h.strip() for h in hits)


@pytest.fixture(scope="module")
def builder_mod():
    return builder


def _lora(**fields):
    """A rank-8 LoRA config as the API hands it to the backend: every field present."""
    return LoraConfig(rank=8, **fields).model_dump()


def _configure(builder_mod, load_dir, save_dir=None, lora=None):
    b = builder_mod.MilesArgumentBuilder(default_save_dir="/tmp/ckpt")
    return b._configure_model_args(
        Namespace(), base_model="/tmp/model", megatron_checkpoint_path="/tmp/mcore",
        lora_config=_lora() if lora is None else lora, debug_train_only=False, load_dir=load_dir,
        model_config=QWEN25_05B, parallel_config={"tensor_parallel_size": 1, "pipeline_parallel_size": 1, "context_parallel_size": 1, "num_gpus": 1}, save_dir=save_dir,
    )


def test_resume_at_create_is_weights_only(builder_mod):
    args = _configure(builder_mod, "/data/ckpt/m/native/iter_0000003")
    assert args.load == "/data/ckpt/m/native/iter_0000003"
    assert args.no_load_optim is True and args.no_load_rng is True and args.finetune is True


def test_no_resume_sets_no_load(builder_mod):
    args = _configure(builder_mod, None)
    assert not getattr(args, "load", None)


def test_save_is_the_models_native_area(builder_mod):
    assert _configure(builder_mod, None, save_dir="/data/ckpt/m/native").save == "/data/ckpt/m/native"
    assert _configure(builder_mod, None).save == "/tmp/ckpt"


def test_miles_parallel_config_keys_are_required():
    b = builder.MilesArgumentBuilder(default_save_dir="/tmp/ckpt")
    with pytest.raises(KeyError, match="tensor_parallel_size"):
        b._configure_model_args(
            Namespace(), base_model="/tmp/model", megatron_checkpoint_path="/tmp/mcore",
            lora_config=_lora(), debug_train_only=False, load_dir=None,
            model_config=QWEN25_05B, parallel_config={"num_gpus": 4}, save_dir=None,
        )


def test_an_mlp_only_lora_adapts_the_mlp_only(builder_mod):
    # Catches an ignored train_attn: an MLP-only adapter (as the cookbook's partial-LoRA test trains) would adapt
    # attention too.
    assert _configure(builder_mod, None, lora=_lora(train_attn=False)).target_modules == ["linear_fc1", "linear_fc2"]


def test_a_lora_that_trains_neither_attention_nor_mlp_is_refused(builder_mod):
    # Catches an empty target list reaching the actors: Megatron Bridge's ModuleMatcher reads no targets as every
    # linear layer, so "train nothing" would train everything.
    with pytest.raises(ValueError, match=re.escape(
            "lora_config trains neither attention nor MLP: the adapter would have no parameters")):
        _configure(builder_mod, None, lora=_lora(train_attn=False, train_mlp=False))


def test_lora_alpha_zero_is_kept(builder_mod):
    """Catches `alpha or rank`: a create with alpha 0 booted miles at the rank, so the LoRA scale was 1 instead of 0."""
    assert _configure(builder_mod, None, lora=_lora(alpha=0)).lora_alpha == 0
    assert _configure(builder_mod, None, lora=_lora()).lora_alpha == 8


def test_a_pool_boot_keeps_alpha_zero(builder_mod):
    """Catches `alpha or rank` on the multi-LoRA CLI: the configure path does not build this list, so a pool
    booted with alpha 0 still passed the rank to parse_args."""
    cli = builder_mod.MilesArgumentBuilder(default_save_dir="/tmp/ckpt")._build_minimal_args(
        hf_model_path="/tmp/model",
        model_config=QWEN25_05B,
        tp_size=1, pp_size=1, cp_size=1,
        megatron_checkpoint_path="/tmp/mcore",
        multi_lora_slots=2,
        lora_config=_lora(alpha=0),
    )
    assert _flag_value(cli, "--lora-alpha") == "0"


def test_a_model_without_lora_has_no_lora_targets(builder_mod):
    # Catches a boot without LoRA that reads the LoRA flags: build_args hands it an empty lora_config.
    assert _configure(builder_mod, None, lora={}).target_modules == []
