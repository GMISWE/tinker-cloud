"""nemo_rl front-end vs the actual upstream sft.yaml (fixture is a verbatim
copy of RL/examples/configs/sft.yaml)."""

import hashlib
import os
import subprocess
import sys

import pytest
import yaml

from lift import ir
from lift.coverage import main as coverage_main
from lift.frontends.nemo_rl import LiftError, elaborate_sft, load_config, resolve
from lift.passes import DEFAULT_PIPELINE, default_registry
from lift.pass_manager import EquivalenceLevel, PassManager

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "testdata", "nemo_rl_sft.yaml")


@pytest.mark.parametrize("defaults", [5, ["base.yaml", 1], {"base.yaml": None}], ids=["scalar", "list-entry", "mapping"])
def test_defaults_requires_a_file_name_or_a_list_of_file_names(tmp_path, defaults):
    """Reject non-lists, every non-string list entry, and mappings rather than iterating their keys."""
    (tmp_path / "base.yaml").write_text("policy: {seed: 1}\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"defaults": defaults}))

    with pytest.raises(LiftError) as error:
        load_config(str(recipe))
    assert str(error.value) == f"{recipe}: defaults is {defaults!r}; expected a file name or a list of file names"


@pytest.mark.parametrize("defaults", [None, []], ids=["null", "empty-list"])
def test_defaults_without_includes_keeps_the_config(tmp_path, defaults):
    """Null is no inheritance; an empty list merges no bases."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"defaults": defaults, "policy": {"seed": 1}}))

    assert load_config(str(recipe)) == {"policy": {"seed": 1}}


def test_a_missing_defaults_file_keeps_its_path_error(tmp_path):
    """A valid file-name entry still reaches the filesystem."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("defaults: missing.yaml\n")

    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_config(str(recipe))


def test_coverage_reports_invalid_defaults_and_continues(tmp_path):
    """The actual CLI keeps both a load-error row and the following good file."""
    (tmp_path / "aa_bad.yaml").write_text("defaults: [1]\n")
    (tmp_path / "zz_good.yaml").write_text(yaml.safe_dump(load_config(FIXTURE)))

    result = subprocess.run(
        [sys.executable, "-m", "lift.coverage", str(tmp_path)], capture_output=True, text=True, check=True
    )

    assert "| aa_bad.yaml | load-error:LiftError | unsupported-class |" in result.stdout
    assert "| zz_good.yaml | sft | lifted |" in result.stdout


def test_defaults_cycle_reports_the_include_chain(tmp_path):
    (tmp_path / "nested").mkdir()
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("defaults: second.yaml\n")
    second.write_text("defaults: nested/../first.yaml\n")

    with pytest.raises(LiftError, match=r"defaults include cycle: .*first\.yaml -> .*second\.yaml -> .*first\.yaml"):
        load_config(str(first))


def test_defaults_can_reuse_a_base_in_separate_branches(tmp_path):
    (tmp_path / "base.yaml").write_text("policy: {seed: 1, lr: 2}\n")
    (tmp_path / "left.yaml").write_text("defaults: base.yaml\npolicy: {seed: 3, left: true}\n")
    (tmp_path / "right.yaml").write_text("defaults: base.yaml\npolicy: {lr: 4}\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("defaults: [left.yaml, right.yaml]\npolicy: {lr: 5}\n")

    # A visited set would falsely reject the right branch; its base is still merged in order.
    assert load_config(str(recipe)) == {"policy": {"seed": 1, "lr": 5, "left": True}}


def test_resolver_mul_and_refs():
    cfg = resolve(
        {
            "a": {"x": 4, "name": "m"},
            "b": "${mul:${a.x}, 2}",
            "c": "${a.name}",
            "d": "pre-${a.name}-post",
        }
    )
    assert cfg["b"] == 8 and cfg["c"] == "m" and cfg["d"] == "pre-m-post"


def test_elaborates_upstream_sft_yaml_completely():
    r = elaborate_sft(FIXTURE)
    assert r.unmapped == []  # every knob classified; U would block emission
    assert ir.well_formedness_errors(r.program) == []
    assert ir.leaks(r.program) == frozenset()


def test_program_fields_match_yaml():
    p = elaborate_sft(FIXTURE).program
    assert p.model_ref == "meta-llama/Llama-3.2-1B"
    assert p.adapter is None  # lora disabled in upstream sft.yaml
    assert p.horizon == 60
    assert p.opt == ir.AdamW(beta1=0.9, beta2=0.98, eps=1e-5, weight_decay=0.1, grad_clip_norm=1.0)
    assert p.lr == ir.ConstLR(5.0e-6)
    assert p.checkpoints.eval_every == 10 and p.checkpoints.save_every == 10
    bs = p.train_dataset
    assert isinstance(bs, ir.Batches) and bs.batch_size == 32 and bs.seed == 42
    tr = bs.inner
    assert isinstance(tr, ir.Truncate) and tr.max_len == 1024
    src = tr.inner.inner.inner.inner
    assert isinstance(src, ir.HubSource) and (src.path, src.split) == ("rajpurkar/squad", "train")


def test_loss_is_global_token_mean_not_microbatch_mean():
    # NLLLoss normalizes by global_valid_toks (loss_functions.py:550-554):
    # grouping-invariant, so micro-batching classifies X and nothing leaks.
    p = elaborate_sft(FIXTURE).program
    assert isinstance(p.loss, ir.Reduce) and p.loss.agg is ir.Agg.MEAN
    assert isinstance(p.loss.denom, ir.Count)
    assert isinstance(p.loss.denom.over, ir.Tokens)


def test_profile_carries_execution_attrs():
    prof = elaborate_sft(FIXTURE).profile
    assert prof["policy.train_micro_batch_size"] == 1
    assert prof["policy.dynamic_batching.enabled"] is False
    assert prof["policy.dynamic_batching.train_mb_tokens"] == 1024  # ${mul:...}
    assert prof["policy.dtensor_cfg.tensor_parallel_size"] == 1
    assert prof["cluster.gpus_per_node"] == 1


def test_pipeline_canonicalizes_lifted_program_at_e0():
    r = elaborate_sft(FIXTURE)
    out, rpt = PassManager(DEFAULT_PIPELINE, default_registry()).run(
        r.program, source=r.source
    )
    assert not rpt.stopped and rpt.guarantee is EquivalenceLevel.E0
    loss = out.loss
    assert isinstance(loss, ir.Reduce) and loss.agg is ir.Agg.SUM
    assert isinstance(loss.weight, ir.ScaledWeight)


MEGATRON_FIXTURE = os.path.join(
    os.path.dirname(__file__), "..", "testdata", "sft_openmathinstruct2_megatron.yaml"
)
BASE_FIXTURE = os.path.join(
    os.path.dirname(__file__), "..", "testdata", "sft_openmathinstruct2.yaml"
)


def _lift_with_template(tmp_path, tokenizer):
    config = load_config(BASE_FIXTURE)
    config["policy"]["tokenizer"].update(tokenizer)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return elaborate_sft(str(path))


@pytest.mark.parametrize("template", ["default", "DeFaUlT"], ids=["default", "case-insensitive"])
def test_default_chat_template_keeps_the_tokenizer_renderer(tmp_path, template):
    """NeMo's sentinel, including mixed case, means the same thing as omitting the key."""
    lifted = _lift_with_template(tmp_path, {"chat_template": template})
    plain = elaborate_sft(BASE_FIXTURE)
    assert lifted.program.hash == plain.program.hash
    assert lifted.assets == plain.assets == {}


def test_null_chat_template_uses_the_upstream_passthrough_text(tmp_path):
    """Explicit null concatenates message content; omission uses the model's template."""
    passthrough = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    lifted = _lift_with_template(tmp_path, {"chat_template": None})
    assert list(lifted.assets.values()) == [passthrough]
    assert lifted.program.hash != elaborate_sft(BASE_FIXTURE).program.hash
    assert lifted.program.hash == _lift_with_template(tmp_path, {"chat_template": passthrough}).program.hash


def test_a_non_string_chat_template_is_refused(tmp_path):
    """An invalid falsy scalar must not silently select the model's template."""
    with pytest.raises(LiftError, match=r"policy\.tokenizer\.chat_template must be a string or null"):
        _lift_with_template(tmp_path, {"chat_template": 0})


@pytest.mark.parametrize("template", ["{{ messages[0]['content'] }}", "", "literal.JINJA"],
                         ids=["inline-jinja", "empty-inline", "case-sensitive-extension"])
def test_inline_chat_templates_are_kept_verbatim(tmp_path, template):
    """Inline text, including an empty template or uppercase suffix, is not a sentinel or file."""
    lifted = _lift_with_template(tmp_path, {"chat_template": template})
    renderer = "jinja:" + hashlib.sha256(template.encode()).hexdigest()[:8]
    assert lifted.assets == {renderer: template}


def test_template_files_are_hashed_from_their_contents(tmp_path):
    """Paths do not enter identity, but editing the file must change it."""
    first = tmp_path / "first.jinja"
    second = tmp_path / "second.jinja"
    first.write_text("default")
    second.write_text("default")
    a = _lift_with_template(tmp_path, {"chat_template": str(first)})
    b = _lift_with_template(tmp_path, {"chat_template": str(second)})
    assert list(a.assets.values()) == ["default"]  # file text is not reinterpreted as a sentinel
    assert a.program.hash == b.program.hash
    first.write_text("{{ messages[0]['content'] }}")
    changed = _lift_with_template(tmp_path, {"chat_template": str(first)})
    assert changed.program.hash != a.program.hash
    assert changed.program.hash == _lift_with_template(
        tmp_path, {"chat_template": first.read_text()}
    ).program.hash


def test_relative_template_paths_use_the_launch_directory(tmp_path, monkeypatch):
    """get_tokenizer opens the path as given, not relative to the config or its includes."""
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    (recipes / "chat.jinja").write_text("wrong config-relative template")
    (tmp_path / "chat.jinja").write_text("launch template")
    monkeypatch.chdir(tmp_path)
    lifted = _lift_with_template(recipes, {"chat_template": "chat.jinja"})
    assert list(lifted.assets.values()) == ["launch template"]


def test_a_missing_template_file_raises_with_its_name(tmp_path, monkeypatch):
    """A config-local file does not rescue a missing launch-relative file."""
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    (recipes / "missing.jinja").write_text("not in the launch directory")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(LiftError, match=r"policy\.tokenizer\.chat_template.*missing\.jinja"):
        _lift_with_template(recipes, {"chat_template": "missing.jinja"})


def test_an_undecodable_template_reports_context_and_coverage_continues(tmp_path, monkeypatch, capsys):
    """Bad file bytes must become a row error, not abort the survey before its next config."""
    template = tmp_path / "chat.jinja"
    template.write_bytes(b"\xff\xfe")
    with pytest.raises(LiftError, match=r"config\.yaml: cannot read policy\.tokenizer\.chat_template.*chat\.jinja"):
        _lift_with_template(tmp_path, {"chat_template": str(template)})
    (tmp_path / "next.yaml").write_text(yaml.safe_dump(load_config(BASE_FIXTURE)))
    monkeypatch.setattr("sys.argv", ["lift.coverage", str(tmp_path)])
    coverage_main()
    output = capsys.readouterr().out
    assert "| config.yaml | sft | error |" in output
    assert str(tmp_path / "config.yaml") in output
    assert "policy.tokenizer.chat_template" in output and str(template) in output
    assert "| next.yaml | sft | lifted |" in output
    assert "strict (E0): lifted 1/2 -> 1 programs" in output


def test_megatron_variant_elaborates_completely():
    r = elaborate_sft(MEGATRON_FIXTURE)
    assert r.unmapped == [] and ir.well_formedness_errors(r.program) == []
    # megatron clip_grad 0.0 = disabled -> None (framework convention)
    assert r.program.opt.grad_clip_norm is None


def test_x_variant_collapse_under_declared_e1_pass():
    # Upstream's megatron twin differs at P-level only by a DEGENERATE 1-step
    # warmup (init_frac ~ 0.9999995). Strict E0 hashes differ; the explicit
    # schedule-fold-warmup (E1) pass collapses the pair — the collapse-ratio theorem.
    from lift.passes import COLLAPSE_PIPELINE

    a = elaborate_sft(BASE_FIXTURE).program
    b = elaborate_sft(MEGATRON_FIXTURE).program
    assert a.hash != b.hash
    pm = PassManager(COLLAPSE_PIPELINE, default_registry())
    ca, ra = pm.run(a)
    cb, rb = pm.run(b)
    assert ca.hash == cb.hash
    assert ra.guarantee is EquivalenceLevel.E0  # base needed no approximation
    assert rb.guarantee is EquivalenceLevel.E1  # twin used the declared E1 fold
