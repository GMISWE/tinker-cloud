"""The certificate of a lifted program: the record that a run of the emitted
program was compared with a run of the source config.

The first stage, dataset identity, needs no GPU and lives in adapter.py. The
second compares training on the same frozen dataset and is driven from
outside this package; this module holds the dataset fingerprint and the
certificate record that driver fills.

The level a certificate measures must equal the level the compilation report
claims from its passes. A difference is a compiler bug.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class StepFingerprint:
    num_tokens: int
    num_loss_tokens: int


def dataset_fingerprint(batches: list[list[tuple[tuple[int, ...], tuple[int, ...]]]]):
    """Per step, the token count and the loss-token count of its batch. Two
    runs on the same dataset agree on every step."""
    return [
        StepFingerprint(
            num_tokens=sum(len(token_ids) for token_ids, _ in batch),
            num_loss_tokens=sum(sum(loss_mask) for _, loss_mask in batch),
        )
        for batch in batches
    ]


def fingerprint_digest(fingerprints: list[StepFingerprint]) -> str:
    body = json.dumps([[step.num_tokens, step.num_loss_tokens] for step in fingerprints])
    return hashlib.sha256(body.encode()).hexdigest()[:16]


class CheckName(StrEnum):
    DATASET_IDENTITY = "dataset-identity"
    STEP0_FINGERPRINT = "step0-fingerprint"
    LOGPROB_PARITY = "logprob-parity"
    ENDPOINT = "endpoint"


class Verdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    DECLARED_TRANSFORM = "DECLARED-T"  # differs, by a transform the ledger declares
    SKIPPED = "SKIPPED"


@dataclass
class Check:
    name: CheckName
    verdict: Verdict
    detail: str = ""


@dataclass
class Certificate:
    source: str
    program_hash: str
    pipeline: str
    claimed_level: str  # the report's guarantee, by name ("E0")
    checks: list[Check] = field(default_factory=list)
    measured_level: str = ""  # filled by the driver of the training comparison
    obligations_waived: list[str] = field(
        default_factory=list
    )  # each waiver is a decision

    @property
    def consistent(self) -> bool:
        """The measured level is the claimed one, and no check failed."""
        return self.measured_level == self.claimed_level and all(
            check.verdict != Verdict.FAIL for check in self.checks
        )

    def to_json(self) -> str:
        return json.dumps(
            self.__dict__,
            default=lambda value: value.__dict__,
            indent=1,
            sort_keys=True,
        )
