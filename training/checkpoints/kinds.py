"""The kinds and the states of a checkpoint. The wire models use them, and so does every backend worker: this module
imports the standard library only."""
from enum import Enum


class CheckpointKind(str, Enum):
    WEIGHTS = "weights"
    SAMPLER_WEIGHTS = "sampler_weights"
    EXTERNAL_WEIGHTS = "external_weights"


class CheckpointStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
