"""What a front-end returns: the program, the ledger that accounts for every
knob of the source config, and the profile of execution settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from lift import ir


class KnobClass(StrEnum):
    """Where a knob of the source config went. The value is the letter the
    ledger prints."""

    PROGRAM = "P"  # part of the TrainIR term
    EXECUTION = "X"  # changes how the program runs, not what it computes; kept in the profile
    TRANSFORM = "T"  # reachable through a named transform, which the ledger records
    INEXPRESSIBLE = "I"  # the tinker surface cannot say it today
    UNKNOWN = "U"  # this front-end does not know the knob; it blocks emission


@dataclass(frozen=True)
class LedgerEntry:
    key: str  # dotted config path
    klass: KnobClass
    value: object = None
    note: str = ""


@dataclass
class LiftResult:
    source: str
    program: ir.Program
    profile: dict[str, object]  # by key: the EXECUTION knobs, and the dataset defaults a native config keeps
    ledger: list[LedgerEntry] = field(default_factory=list)
    # digest -> full text for artifacts the term references only by digest
    # (e.g. jinja chat templates): program identity stays hash-based, while
    # adapters/certifiers can execute the artifact.
    assets: dict[str, str] = field(default_factory=dict)

    @property
    def unmapped(self) -> list[LedgerEntry]:
        return [entry for entry in self.ledger if entry.klass == KnobClass.UNKNOWN]

    @property
    def inexpressible(self) -> list[LedgerEntry]:
        return [entry for entry in self.ledger if entry.klass == KnobClass.INEXPRESSIBLE]

    @property
    def emittable(self) -> bool:
        """An unknown knob blocks emission, and so does an inexpressible one
        unless its obligation is waived at emission. A config that parses is
        not thereby covered."""
        return not self.unmapped and not self.inexpressible
