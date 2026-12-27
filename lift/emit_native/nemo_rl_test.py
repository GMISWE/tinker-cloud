"""Reverse direction: TrainIR -> sft.yaml, closed by the SEMANTIC round-trip —
re-elaborating the emitted yaml must reproduce the original program hash.
Byte-comparing yaml would be the wrong test; program identity is the claim."""

import os
from dataclasses import replace

import pytest
import yaml

from lift import ir
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass, NativeEmission
from lift.frontends.nemo_rl import elaborate_sft, load_config
from lift.passes import default_registry
from lift.pass_manager import PassManager

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "testdata", "nemo_rl_sft.yaml")


def _emit_native(lifted):
    reg = default_registry()
    reg["convert-trainir-to-nemo-rl"] = EmitNativeNemoRLPass(
        profile=lifted.profile, assets=lifted.assets
    )
    return PassManager("convert-trainir-to-nemo-rl", reg).run(lifted.program)


def test_semantic_round_trip(tmp_path):
    lifted = elaborate_sft(FIXTURE)
    out, rpt = _emit_native(lifted)
    assert not rpt.stopped
    assert isinstance(out, NativeEmission)

    emitted = tmp_path / "roundtrip.yaml"
    emitted.write_text(out.yaml_text)
    again = elaborate_sft(str(emitted))
    assert again.program.hash == lifted.program.hash
    assert again.unmapped == []


def test_rightward_i_ledger_linear_schedule_refused():
    lifted = elaborate_sft(FIXTURE)
    prog = replace(lifted.program, lr=ir.LinearLR(5e-6))
    reg = default_registry()
    reg["convert-trainir-to-nemo-rl"] = EmitNativeNemoRLPass(lifted.profile, lifted.assets)
    _, rpt = PassManager("convert-trainir-to-nemo-rl", reg).run(prog)
    assert rpt.stopped and "no LR scheduler" in rpt.records[0].refusal.reason


def test_rightward_i_ledger_weighted_loss_refused():
    lifted = elaborate_sft(FIXTURE)
    weighted = ir.Reduce(ir.Agg.SUM, None, ir.Tokens(), ir.PerTokenLoss("ce"), ir.DataWeight())
    prog = replace(lifted.program, loss=weighted)  # pure sum, no global-mean fold
    reg = default_registry()
    reg["convert-trainir-to-nemo-rl"] = EmitNativeNemoRLPass(lifted.profile, lifted.assets)
    _, rpt = PassManager("convert-trainir-to-nemo-rl", reg).run(prog)
    assert rpt.stopped and "NLLLoss" in rpt.records[0].refusal.reason


def test_canonicalized_loss_form_also_accepted():
    lifted = elaborate_sft(FIXTURE)
    prog, rpt0 = PassManager("loss-canonicalize", default_registry()).run(lifted.program)
    assert not rpt0.stopped
    reg = default_registry()
    reg["convert-trainir-to-nemo-rl"] = EmitNativeNemoRLPass(lifted.profile, lifted.assets)
    out, rpt = PassManager("convert-trainir-to-nemo-rl", reg).run(prog)
    assert not rpt.stopped and isinstance(out, NativeEmission)


def test_truncate_policy_mismatch_refused():
    lifted = elaborate_sft(FIXTURE)
    bs = lifted.program.train_dataset
    prog = replace(
        lifted.program, train_dataset=replace(bs, inner=replace(bs.inner, policy="truncate"))
    )
    reg = default_registry()
    reg["convert-trainir-to-nemo-rl"] = EmitNativeNemoRLPass(lifted.profile, lifted.assets)
    _, rpt = PassManager("convert-trainir-to-nemo-rl", reg).run(prog)
    assert rpt.stopped and "overlength" in rpt.records[0].refusal.reason

_OMITTED = object()


def _lift_with_chat_template(tmp_path, template=_OMITTED):
    config = load_config(FIXTURE)
    tokenizer = config["policy"]["tokenizer"]
    tokenizer.pop("chat_template")
    if template is not _OMITTED:
        tokenizer["chat_template"] = template
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return elaborate_sft(str(path))


def _template_file(tmp_path, text):
    path = tmp_path / "chat.jinja"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("text, reading", [("DeFault", "sentinel"), ("other.jinja", "path")],
                         ids=["sentinel-in-any-case", "jinja-suffix"])
def test_template_text_the_framework_would_reinterpret_is_refused(tmp_path, text, reading):
    """Written inline, the file's text would select the model's template or open another file."""
    lifted = _lift_with_chat_template(tmp_path, _template_file(tmp_path, text))
    out, rpt = _emit_native(lifted)
    assert rpt.stopped and not isinstance(out, NativeEmission)
    assert reading in rpt.records[0].refusal.reason


@pytest.mark.parametrize("reference", ["amount", "policy.model_name"],
                         ids=["unresolved-reference", "silently-resolved-reference"])
def test_template_file_interpolation_cannot_be_emitted_inline(tmp_path, reference):
    """Config interpolation would reject an unknown reference or silently replace a known one."""
    text = "Cost: ${" + reference + "} {{ messages[0]['content'] }}"
    lifted = _lift_with_chat_template(tmp_path, _template_file(tmp_path, text))
    assert list(lifted.assets.values()) == [text]
    out, rpt = _emit_native(lifted)
    assert rpt.stopped and not isinstance(out, NativeEmission)
    assert "interpolation" in rpt.records[0].refusal.reason


@pytest.mark.parametrize("template", [_OMITTED, None, "default\n", "other.JINJA",
                                     "Cost: $5 {{ messages[0]['content'] }}"],
                         ids=["omitted", "null-passthrough", "file-sentinel-with-newline",
                              "file-uppercase-suffix", "literal-dollar-with-jinja"])
def test_chat_template_round_trips_through_the_native_config(tmp_path, template):
    """Text the framework reads as inline template text is written inline and keeps its identity."""
    if isinstance(template, str):
        template = _template_file(tmp_path, template)
    lifted = _lift_with_chat_template(tmp_path, template)
    out, rpt = _emit_native(lifted)
    assert not rpt.stopped and isinstance(out, NativeEmission)
    emitted = tmp_path / "roundtrip.yaml"
    emitted.write_text(out.yaml_text)
    again = elaborate_sft(str(emitted))
    assert again.program.hash == lifted.program.hash
    assert again.assets == lifted.assets
