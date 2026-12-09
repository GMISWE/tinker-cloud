"""What lift prints and emits for the three test configs, pinned as digests. The
ledger, the profile and the native yaml read no IR name, so a rename or a
restructuring that changes one has changed behaviour. The recipe's dataset spec
holds the source and mapping nodes and the evaluation dataset in canonical form,
so its digest also changes when one of those nodes is renamed."""

import hashlib
import json
import os

import pytest

from lift.coverage import render, survey
from lift.emit import EMIT_PIPELINE, emit_registry
from lift.emit_native.nemo_rl import EmitNativeNemoRLPass
from lift.frontends.nemo_rl import elaborate_sft
from lift.pass_manager import PassManager
from lift.passes import PERMISSIVE_PIPELINE, default_registry

TESTDATA = os.path.join(os.path.dirname(__file__), "testdata")
REFUSED = "refused"

# config -> (ledger, profile, EmitResult hash, native yaml hash), each cut to 16 hex digits
DIGESTS = {
    "nemo_rl_sft.yaml": ("bae803eaf3f4081d", "80619b0d42bc0929", "8664e37f19cb63f4", "3983a7342994819a"),
    "sft_openmathinstruct2.yaml": ("752bbf2bc517f5bd", "06938aee170c1862", "5139c041c5081e28", "964e9635aca7fe00"),
    "sft_openmathinstruct2_megatron.yaml": ("973c5642c7f2f3a6", "f657d514fc213eef", REFUSED, REFUSED),
}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _emission(pipeline: str, registry: dict, program) -> str:
    """The emission's hash, or REFUSED when the schedule stops it."""
    emitted, report = PassManager(pipeline, registry).run(program)
    if report.stopped:
        assert "WarmupLR" in report.records[-1].refusal.reason
        return REFUSED
    return emitted.hash[:16]


@pytest.mark.parametrize("config", sorted(DIGESTS))
def test_a_config_lifts_and_emits_what_it_did(config):
    """Catches a knob that moved in the ledger, changed its class, value or note,
    or left the profile, and a recipe or a native yaml that differs by one value:
    the ledger's order and each emission's every field enter these digests."""
    lifted = elaborate_sft(os.path.join(TESTDATA, config))
    ledger = _digest([[entry.key, entry.klass.value, repr(entry.value), entry.note] for entry in lifted.ledger])
    recipe = _emission(EMIT_PIPELINE, emit_registry(), lifted.program)
    native_pass = EmitNativeNemoRLPass(profile=lifted.profile, assets=lifted.assets)
    native = _emission(native_pass.name, default_registry() | {native_pass.name: native_pass}, lifted.program)
    assert (ledger, _digest(lifted.profile), recipe, native) == DIGESTS[config]


def test_the_coverage_table_prints_what_it_did():
    """Catches a level printed by another name than E0, a ledger class printed
    by its full name or in another order, and a status that changed its text."""
    lines = render(survey(TESTDATA)).splitlines()
    assert lines[0] == "| config | algo | status | E | P/X/T/I/U | blockers |"
    assert lines[2:5] == [
        "| nemo_rl_sft.yaml | sft | lifted | E0 | 35/119/0/0/0 |  |",
        "| sft_openmathinstruct2.yaml | sft | lifted | E0 | 36/43/1/0/0 |  |",
        "| sft_openmathinstruct2_megatron.yaml | sft | lifted | E0 | 42/82/1/0/0 |  |",
    ]
    assert lines[6].startswith("strict (E0): lifted 3/3 -> 3 programs")
    assert lines[7].startswith("approx (E1 sched): lifted 3/3 -> 2 programs")


def test_a_report_names_levels_and_statuses_in_json():
    """Catches a report whose JSON writes the guarantee as an integer (json does
    that to an IntEnum unasked) or a status by an enum's member name: the gates
    and the recorded certificates read E0/E1/E2."""
    lifted = elaborate_sft(os.path.join(TESTDATA, "sft_openmathinstruct2_megatron.yaml"))
    _, report = PassManager(PERMISSIVE_PIPELINE, default_registry()).run(lifted.program)
    serialized = json.loads(report.to_json())
    assert serialized["guarantee"] == "E0"
    assert {record["level"] for record in serialized["records"]} == {"E0"}
    assert {record["status"] for record in serialized["records"]} <= {"unchanged", "changed", "refused", "error"}
    assert "changed" in {record["status"] for record in serialized["records"]}
