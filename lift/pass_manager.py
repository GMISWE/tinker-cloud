"""Pass infrastructure over TrainIR, after LLVM's new pass manager.

A pipeline is a string of pass names, `a,b<k=v;k2=v2>,c`; the manager runs
them in order over one unit and records each outcome in a report. The IR is
immutable, so an analysis is cached by (analysis, term hash) and nothing ever
invalidates it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Protocol

from lift import ir


class EquivalenceLevel(IntEnum):
    """How close a pass keeps the program to its source.

    E0: the same program exactly. E1: a declared approximation with a stated
    bound. E2: a declared change of semantics."""

    E0 = 0
    E1 = 1
    E2 = 2


def weaker(a: EquivalenceLevel, b: EquivalenceLevel) -> EquivalenceLevel:
    """The level a pipeline holds after passes at levels a and b: the weaker one."""
    return max(a, b)


# --- outcomes ------------------------------------------------------------------


class Status(StrEnum):
    UNCHANGED = "unchanged"
    CHANGED = "changed"
    REFUSED = "refused"
    ERROR = "error"


@dataclass(frozen=True)
class Refusal:
    """A pass declining a term it cannot handle within its level."""

    reason: str
    witness: dict  # canonical form of the offending subterm
    provenance: str = ""  # source and key of the witness, when it has one


@dataclass(frozen=True)
class Outcome:
    status: Status
    term: ir.Node | None = None  # set iff CHANGED
    refusal: Refusal | None = None  # set iff REFUSED
    errors: tuple[str, ...] = ()  # set iff ERROR

    @staticmethod
    def unchanged() -> Outcome:
        return Outcome(Status.UNCHANGED)

    @staticmethod
    def changed(term: ir.Node) -> Outcome:
        return Outcome(Status.CHANGED, term=term)

    @staticmethod
    def refused(reason: str, witness: ir.Node) -> Outcome:
        provenance = ""
        loc = witness.loc
        if loc.src or loc.key:
            provenance = f"{loc.src}:{loc.key}"
        return Outcome(Status.REFUSED, refusal=Refusal(reason, witness.canon(), provenance))

    @staticmethod
    def error(*errors: str) -> Outcome:
        return Outcome(Status.ERROR, errors=tuple(errors))


class Pass(Protocol):
    name: str
    level: EquivalenceLevel

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome: ...


# --- analyses ------------------------------------------------------------------

Analysis = Callable[[ir.Node], object]

ANALYSES: dict[str, Analysis] = {
    "well-formedness": ir.well_formedness_errors,
    "leaks": ir.leaks,
    "free-attrs": ir.free_attrs,
    "holes": ir.holes,
    "hash": lambda node: node.hash,
}


class AnalysisManager:
    def __init__(self, registry: dict[str, Analysis] | None = None):
        self._registry = dict(registry or ANALYSES)
        self._cache: dict[tuple[str, str], object] = {}

    def get(self, name: str, term: ir.Node):
        key = (name, term.hash)
        if key not in self._cache:
            self._cache[key] = self._registry[name](term)
        return self._cache[key]


# --- report --------------------------------------------------------------------


@dataclass
class PassRecord:
    name: str
    status: Status
    level: str  # the pass's EquivalenceLevel, by name
    time_ms: float
    refusal: Refusal | None = None
    errors: tuple[str, ...] = ()
    hash_after: str = ""


@dataclass
class CompilationReport:
    pipeline: str
    source: str = ""
    records: list[PassRecord] = field(default_factory=list)
    guarantee: EquivalenceLevel = EquivalenceLevel.E0  # the weakest level of the passes that changed the unit
    stopped: bool = False
    leaks: tuple[str, ...] = ()
    holes: tuple[dict, ...] = ()
    final_hash: str = ""
    analyses: dict = field(default_factory=dict)

    def to_json(self) -> str:
        def encode(value):
            if isinstance(value, (Refusal, PassRecord)):
                return value.__dict__
            if isinstance(value, frozenset):
                return sorted(value)
            raise TypeError(type(value).__name__)

        # json writes an IntEnum as its integer and never asks `encode`: name the level here
        fields = {**self.__dict__, "guarantee": self.guarantee.name}
        return json.dumps(fields, default=encode, indent=1, sort_keys=True)


# --- pipeline parsing ----------------------------------------------------------


def _split_stages(pipeline: str) -> list[str]:
    """The pipeline cut at the commas that are outside every <...>."""
    depth, stage = 0, ""
    stages: list[str] = []
    for char in pipeline:
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        if char == "," and depth == 0:
            stages.append(stage)
            stage = ""
        else:
            stage += char
    if depth != 0:
        raise ValueError(f"unbalanced <> in pipeline: {pipeline}")
    if stage:
        stages.append(stage)
    return stages


def parse_pipeline(pipeline: str) -> list[tuple[str, dict]]:
    """ "a,b<k=v;k2=v2>,c" -> [(a,{}), (b,{k:v,k2:v2}), (c,{})]."""
    parsed: list[tuple[str, dict]] = []
    for stage in _split_stages(pipeline):
        stage = stage.strip()
        if not stage:
            continue
        if "<" not in stage:
            parsed.append((stage, {}))
            continue
        name, rest = stage.split("<", 1)
        body = rest.rsplit(">", 1)[0]
        options = {}
        for pair in body.split(";"):
            if not pair:
                continue
            key, _, value = pair.partition("=")
            options[key.strip()] = value.strip()
        parsed.append((name.strip(), options))
    return parsed


REQUIRE = "require"


def require_name(analysis: str) -> str:
    """The name of the pass that forces `analysis`, in LLVM's form."""
    return f"{REQUIRE}<{analysis}>"


def _registered(name: str, options: dict) -> tuple[str, dict]:
    """A parsed stage as (registry key, the pass's options). `require<x>` parses
    as the name `require` with the bare option x; its registry key is the whole
    text and it takes no options."""
    if name == REQUIRE:
        if len(options) != 1:
            raise ValueError(f"{REQUIRE} takes one analysis, as {require_name('hash')}; got options {sorted(options)}")
        (analysis,) = options
        return require_name(analysis), {}
    return name, options


DEFAULT_REFUSAL_POLICY = "abort"


def _repair_pass(policy: str) -> str | None:
    """The pass a refusal policy runs in place of the refused one; None for
    `abort` and `skip`. Any other policy than these and `repair:<pass>` raises."""
    if policy in ("abort", "skip"):
        return None
    if policy.startswith("repair:"):
        return policy.split(":", 1)[1]
    raise ValueError(f"unknown refusal policy: {policy}")


# --- the manager ---------------------------------------------------------------


class PassManager:
    def __init__(
        self,
        pipeline: str,
        registry: dict[str, Pass],
        verify_each: bool = True,
        analyses: dict[str, Analysis] | None = None,
    ):
        self.pipeline_str = pipeline
        self.stages = [_registered(name, options) for name, options in parse_pipeline(pipeline)]
        self.registry = registry
        self.verify_each = verify_each
        self.analyses = AnalysisManager(analyses)
        for name, options in self.stages:
            repair = _repair_pass(options.get("policy", DEFAULT_REFUSAL_POLICY))
            for required in (name, repair):
                if required is not None and required not in registry:
                    raise KeyError(f"unknown pass: {required}")

    def run(self, unit, source: str = "") -> tuple[object, CompilationReport]:
        """Runs the pipeline over `unit` and returns the last unit with the report.

        The unit is usually an ir.Program. A lowering hands the next pass a unit
        that is not a Node; for such a unit the Node-only checks (well-formedness,
        hole conservation, the leak and hole lists) are skipped."""
        report = CompilationReport(pipeline=self.pipeline_str, source=source)
        for name, options in self.stages:
            unit, stop = self._run_stage(name, options, unit, report)
            if stop:
                report.stopped = True
                break
        if isinstance(unit, ir.Node):
            report.leaks = tuple(sorted(self.analyses.get("leaks", unit)))  # type: ignore[arg-type]
            report.holes = tuple(hole.canon() for hole in self.analyses.get("holes", unit))  # type: ignore[union-attr]
        report.final_hash = unit.hash if isinstance(unit, ir.Node) else ""
        return unit, report

    def _run_stage(self, name: str, options: dict, unit, report: CompilationReport) -> tuple[object, bool]:
        """Runs one pass and records it. Returns the unit to go on with, and
        whether the pipeline stops here."""
        pass_ = self.registry[name]
        holes_before = len(ir.holes(unit)) if isinstance(unit, ir.Node) else None
        started = time.perf_counter()
        outcome = pass_.run(unit, self.analyses, options)
        elapsed_ms = (time.perf_counter() - started) * 1e3
        record = PassRecord(name=name, status=outcome.status, level=pass_.level.name, time_ms=round(elapsed_ms, 3))
        report.records.append(record)

        if outcome.status == Status.ERROR:
            record.errors = outcome.errors
            return unit, True
        if outcome.status == Status.REFUSED:
            record.refusal = outcome.refusal
            return self._after_refusal(options.get("policy", DEFAULT_REFUSAL_POLICY), unit, report)
        if outcome.status == Status.CHANGED:
            if outcome.term is None:
                raise ValueError(f"pass {name!r} reported changed without a term")
            report.guarantee = weaker(report.guarantee, pass_.level)
            fills_holes = bool(options.get("fills_holes"))
            record.errors = self._errors_of_change(outcome.term, holes_before, fills_holes)
            if record.errors:
                record.status = Status.ERROR
                return unit, True
            record.hash_after = outcome.term.hash
            return outcome.term, False
        if outcome.status == Status.UNCHANGED:
            return unit, False
        raise ValueError(f"pass {name!r} returned an unknown status: {outcome.status!r}")

    def _after_refusal(self, policy: str, unit, report: CompilationReport) -> tuple[object, bool]:
        """What the stage's `policy` option makes of a refusal: `abort` stops the
        pipeline, `skip` goes on without the pass, `repair:<pass>` runs that pass
        in its place."""
        repair = _repair_pass(policy)
        if repair is not None:
            return self._run_stage(repair, {}, unit, report)
        return unit, policy == "abort"

    def _errors_of_change(self, changed, holes_before: int | None, fills_holes: bool) -> tuple[str, ...]:
        """Why a changed unit cannot be accepted; () when it can. A pass may not
        add or drop a hole unless its stage says `fills_holes`, and with
        verify_each the new term must be well formed."""
        if not isinstance(changed, ir.Node):
            return ()
        if holes_before is not None and len(ir.holes(changed)) != holes_before and not fills_holes:
            return ("hole count changed by pass",)
        if self.verify_each:
            return tuple(self.analyses.get("well-formedness", changed))  # type: ignore[arg-type]
        return ()
