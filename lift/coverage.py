"""Survey of a directory of shipped configs: lift each one, print its ledger
counts, and count how many distinct programs the configs come to. A config
this report calls lifted is still not certified; this is the static half.

Usage: python -m lift.coverage <configs_dir> [--recursive] [--json]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import yaml

from lift.frontends.base import KnobClass
from lift.frontends.nemo_rl import LiftError, elaborate_sft, load_config
from lift.pass_manager import PassManager
from lift.passes import COLLAPSE_PIPELINE, DEFAULT_PIPELINE, default_registry

ALGO_KEYS = ("sft", "grpo", "dpo", "rm", "distillation")


class RowStatus(StrEnum):
    LIFTED = "lifted"
    UNSUPPORTED_CLASS = "unsupported-class"  # not an SFT config
    BLOCKED = "blocked"  # a knob or a pass stops emission
    ERROR = "error"


@dataclass
class Row:
    file: str
    algo: str
    status: RowStatus
    guarantee: str = ""
    program_hash: str = ""
    approx_hash: str = ""  # after the pipeline that also folds degenerate warmups (E1)
    counts: dict[str, int] = field(default_factory=dict)  # ledger entries per KnobClass
    unmapped: list[str] = field(default_factory=list)
    inexpressible: list[str] = field(default_factory=list)
    note: str = ""


def _algo_of(path: Path) -> str:
    try:
        config = load_config(str(path))  # follows the `defaults:` include chain
    except (yaml.YAMLError, LiftError, OSError) as error:
        return f"load-error:{error.__class__.__name__}"
    for key in ALGO_KEYS:
        if key in config:
            return key
    return "unknown"


def _survey_sft(relative: str, path: Path) -> Row:
    try:
        lifted = elaborate_sft(str(path))
    except LiftError as error:
        return Row(relative, "sft", RowStatus.ERROR, note=str(error))
    strict, report = PassManager(DEFAULT_PIPELINE, default_registry()).run(lifted.program, source=relative)
    collapsed, _ = PassManager(COLLAPSE_PIPELINE, default_registry()).run(lifted.program, source=relative)
    counts = Counter(entry.klass for entry in lifted.ledger)
    blocked = not lifted.emittable or report.stopped
    return Row(
        relative,
        "sft",
        RowStatus.BLOCKED if blocked else RowStatus.LIFTED,
        guarantee=report.guarantee.name,
        program_hash=strict.hash[:12],
        approx_hash=collapsed.hash[:12],
        counts=dict(sorted(counts.items())),
        unmapped=[entry.key for entry in lifted.unmapped],
        inexpressible=[entry.key for entry in lifted.inexpressible],
        note="pipeline stopped" if report.stopped else "",
    )


def survey(config_dir: str, recursive: bool = False) -> list[Row]:
    root = Path(config_dir)
    paths = sorted(root.rglob("*.yaml") if recursive else root.glob("*.yaml"))
    rows: list[Row] = []
    for path in paths:
        relative = str(path.relative_to(root))
        algo = _algo_of(path)
        if algo != "sft":
            rows.append(Row(relative, algo, RowStatus.UNSUPPORTED_CLASS))
        else:
            rows.append(_survey_sft(relative, path))
    return rows


def collapse(rows: list[Row], attr: str = "program_hash") -> dict[str, list[str]]:
    """The lifted files, grouped by the hash named `attr`."""
    groups: dict[str, list[str]] = {}
    for row in rows:
        if row.status == RowStatus.LIFTED:
            groups.setdefault(getattr(row, attr), []).append(row.file)
    return groups


def render(rows: list[Row]) -> str:
    lines = [
        "| config | algo | status | E | P/X/T/I/U | blockers |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        counts = row.counts
        per_class = "/".join(str(counts.get(klass, 0)) for klass in KnobClass) if counts else ""
        blockers = "; ".join(row.unmapped + row.inexpressible) or row.note
        lines.append(f"| {row.file} | {row.algo} | {row.status} | {row.guarantee} | {per_class} | {blockers} |")
    lifted = [row for row in rows if row.status == RowStatus.LIFTED]
    lines.append("")
    for label, attr in (
        ("strict (E0)", "program_hash"),
        ("approx (E1 sched)", "approx_hash"),
    ):
        groups = collapse(rows, attr)
        lines.append(f"{label}: lifted {len(lifted)}/{len(rows)} -> {len(groups)} programs")
        for program_hash, files in sorted(groups.items()):
            if len(files) > 1:
                lines.append(f"  collapse {program_hash}: {', '.join(files)}")
    return "\n".join(lines)


def main() -> None:
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    rows = survey(args[0], recursive="--recursive" in sys.argv)
    print(render(rows))
    if "--json" in sys.argv:
        print(json.dumps([row.__dict__ for row in rows], indent=1))


if __name__ == "__main__":
    main()
