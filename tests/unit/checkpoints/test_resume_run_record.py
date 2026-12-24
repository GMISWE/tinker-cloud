"""A training load of a sampler checkpoint reads the record of the run that saved it."""
import pytest

from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import CheckpointKindMismatch, CheckpointNotFound, CheckpointSaveOptions

SAVE_OPTIONS = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)


@pytest.fixture
def sampler_checkpoint(store):
    ticket = store.begin_save("m", CheckpointKind.SAMPLER_WEIGHTS, "s1", options=SAVE_OPTIONS, optimizer_config={"type": "adamw"})
    store.complete(ticket)
    return ticket


def test_a_sampler_checkpoint_without_its_run_record_is_not_found(store, sampler_checkpoint):
    """Without the check the load indexes None: a 500 for a path the client can name."""
    with pytest.raises(CheckpointNotFound) as raised:
        store.resolve_resume(sampler_checkpoint.ref, optimizer=False)
    assert str(raised.value) == f"Training run m of {sampler_checkpoint.ref.uri} not found"
    assert raised.value.status_code == 404


@pytest.mark.parametrize("is_lora", [True, False])
def test_a_sampler_checkpoint_with_its_run_record_answers_by_the_run(store, sampler_checkpoint, is_lora):
    """A lookup that refused every run, or admitted every run, passes the case above."""
    store.save_run("m", {"base_model": "b", "is_lora": is_lora})
    if is_lora:
        assert store.resolve_resume(sampler_checkpoint.ref, optimizer=False) == sampler_checkpoint.root
    else:
        with pytest.raises(CheckpointKindMismatch, match="full fine-tune"):
            store.resolve_resume(sampler_checkpoint.ref, optimizer=False)
