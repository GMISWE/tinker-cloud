"""A save writes a directory of its own, and one write to the state server makes it the checkpoint."""
import asyncio
import shutil

import pytest
from tinkercloud_state_client import StateRefused, StateUnavailable

from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import (
    CheckpointExists,
    CheckpointFailed,
    CheckpointNotFound,
    CheckpointPending,
    CheckpointSaveOptions,
    CheckpointStore,
)
from tinkercloud.training.state.records import Records

from ..conftest import raw_command

W, S = CheckpointKind.WEIGHTS, CheckpointKind.SAMPLER_WEIGHTS
OVER = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)
KEEP = CheckpointSaveOptions(ttl_seconds=None, overwrite=False, user_metadata=None)
GONE = CheckpointSaveOptions(ttl_seconds=0, overwrite=True, user_metadata=None)


@pytest.fixture
def saves(tmp_path, records):
    return CheckpointStore(tmp_path / "ckpt", records, "e")


async def begin(store, name="c", options=OVER, model="m", kind=W, **kw):
    return await store.begin_save(model, kind, name, options=options, optimizer_config={"type": "adamw"}, **kw)


async def saved(store, name="c", data=b"old", **kw):
    ticket = await begin(store, name, **kw)
    (ticket.root / "f").write_bytes(data)
    await store.complete(ticket)
    return ticket


def test_an_overwrite_answers_pending_and_leaves_the_old_bytes_until_it_completes(saves):
    async def main():
        old = await saved(saves)
        new = await begin(saves)
        assert new.root != old.root and (old.root / "f").read_bytes() == b"old"
        with pytest.raises(CheckpointPending):
            await saves.require(new.ref)
        assert [r["status"] for r in await saves.list("m")] == ["pending"]
        assert await saves.usage() == (1, 3)
        (new.root / "f").write_bytes(b"newer")
        await saves.complete(new)
        rec = await saves.require(new.ref)
        assert saves.root(rec) == new.root and rec["size_bytes"] == 5 and rec["step"] == 2
        assert old.root.exists()                      # removed after the delay, not by the completion
        assert await saves.remove_dropped() == 0
        assert await saves.remove_dropped(older_than_s=-1) == 1
        assert not old.root.parent.exists() and new.root.exists()
    asyncio.run(main())


def test_a_failed_overwrite_leaves_the_old_checkpoint_as_it_was(saves):
    async def main():
        old = await saved(saves)
        before = await saves.get(old.ref)
        new = await begin(saves, options=GONE)
        await saves.fail(new, "disk full")
        assert await saves.get(old.ref) == before and (old.root / "f").read_bytes() == b"old"
        assert await saves.remove_dropped(older_than_s=-1) == 1 and not new.root.parent.exists()
    asyncio.run(main())


def test_a_failed_first_save_reads_failed_and_a_later_failure_keeps_the_first_error(saves):
    async def main():
        t = await begin(saves)
        await saves.fail(t, "disk full")
        await saves.fail(t, "again")
        with pytest.raises(CheckpointFailed, match="disk full"):
            await saves.require(t.ref)
        await begin(saves, options=KEEP)              # a failed name is free
    asyncio.run(main())


def test_a_late_fail_or_complete_of_a_settled_save_touches_no_later_save(saves):
    async def main():
        first = await begin(saves)
        await saves.complete(first)
        await saves.fail(first, "late")               # the completion stood, its answer was lost
        assert (await saves.require(first.ref))["step"] == 1
        second = await begin(saves)
        await saves.fail(first, "late")
        with pytest.raises(CheckpointNotFound):
            await saves.complete(first)
        assert (await saves.get(second.ref))["status"] == "pending"
        await saves.complete(second)
    asyncio.run(main())


def test_of_many_saves_of_one_name_at_once_one_begins(saves):
    async def main():
        results = await asyncio.gather(*(begin(saves) for _ in range(20)), return_exceptions=True)
        assert sum(isinstance(r, CheckpointExists) for r in results) == 19
        steps = await asyncio.gather(*(saves.record_store.next_step("m") for _ in range(50)))
        assert len(set(steps)) == 50 and min(steps) == 21
    asyncio.run(main())


def test_a_ttl_and_a_delete_at_once_never_bring_the_record_back(saves):
    async def main():
        for i in range(30):
            t = await saved(saves, f"c{i}")
            await asyncio.gather(saves.set_ttl(t.ref, 60), saves.delete(t.ref))
            assert await saves.get(t.ref) is None
        assert await saves.record_store.models() == []
    asyncio.run(main())


def test_a_change_during_a_save_is_refused(saves):
    async def main():
        t = await saved(saves)
        await begin(saves)
        with pytest.raises(CheckpointPending):
            await saves.delete(t.ref)
        with pytest.raises(CheckpointPending):
            await saves.set_ttl(t.ref, 5)
    asyncio.run(main())


def test_a_delete_ends_at_the_record_and_a_stuck_directory_is_tried_again(saves, monkeypatch):
    async def main():
        t = await saved(saves)
        real = shutil.rmtree

        def stuck(path, **kw):
            raise PermissionError(13, "Permission denied", str(path))
        monkeypatch.setattr(shutil, "rmtree", stuck)
        assert await saves.delete(t.ref) and await saves.get(t.ref) is None
        assert await saves.remove_dropped(older_than_s=-1) == 0 and t.root.exists()
        monkeypatch.setattr(shutil, "rmtree", real)
        assert await saves.remove_dropped(older_than_s=-1) == 1 and not t.root.exists()
        assert await saves.remove_dropped(older_than_s=-1) == 0
    asyncio.run(main())


@pytest.mark.parametrize("drop", ["delete", "overwrite", "expire"])
def test_a_dropped_directory_stays_until_the_last_load_of_it_ends(saves, drop):
    """A load waits in its backend's queue. Its files went REMOVE_AFTER_S after the checkpoint did, and the ranks
    found none. A directory no load reads still goes meanwhile."""
    async def main():
        t, other = await saved(saves), await saved(saves, "other")
        first, second = saves.loading(t.ref, optimizer=True), saves.loading(t.ref, optimizer=False)
        assert await first.__aenter__() == t.root and await second.__aenter__() == t.root
        if drop == "delete":
            assert await saves.delete(t.ref)
        elif drop == "overwrite":
            await saved(saves, data=b"new")
        else:
            assert await saves.set_ttl(t.ref, 0) and await saves.sweep_expired() == 1
        assert await saves.delete(other.ref)
        assert await saves.remove_dropped(older_than_s=-1) == 1 and not other.root.exists()
        await first.__aexit__(None, None, None)
        assert await saves.remove_dropped(older_than_s=-1) == 0 and (t.root / "f").read_bytes() == b"old"
        await second.__aexit__(None, None, None)
        assert await saves.remove_dropped(older_than_s=-1) == 1 and not t.root.exists()
    asyncio.run(main())


def test_a_restart_fails_this_engines_unfinished_saves_and_sweeps_only_its_own(saves, records, tmp_path):
    async def main():
        other = CheckpointStore(tmp_path / "ckpt", records, "other")
        old = await saved(saves)
        await begin(saves)
        theirs = await begin(other, model="n")
        expired = await saved(other, "x", model="n", options=GONE)
        again = CheckpointStore(tmp_path / "ckpt", records, "e")
        assert await again.fail_unfinished() == 1 and await again.sweep_expired() == 0
        assert (await again.require(old.ref))["step"] == 1
        assert (await again.get(theirs.ref))["status"] == "pending"
        assert await other.sweep_expired() == 1 and await other.get(expired.ref) is None
    asyncio.run(main())


@pytest.mark.parametrize("name", ["é", "a}b{c", "a--b", "x\ny", "%41", "saves", "c" * 230, '"\\', "\x7f"])
def test_any_name_a_client_may_choose_round_trips(saves, name):
    async def main():
        t = await saved(saves, name)
        assert (await saves.require(t.ref))["name"] == name and list(await saves.files(t.ref)) == ["f"]
        assert [r["uri"] for r in await saves.list("m")] == [t.ref.uri]
        assert await saves.delete(t.ref) and await saves.remove_dropped(older_than_s=-1) == 1 and not t.root.exists()
    asyncio.run(main())


def test_a_save_that_ends_while_the_state_server_is_down_is_settled_once_it_is_back(tmp_path, own_state_server):
    url, stop, start = own_state_server
    store = CheckpointStore(tmp_path, Records(url), "e")

    async def main():
        old = await saved(store)
        new = await begin(store)
        await asyncio.to_thread(stop)
        with pytest.raises(StateUnavailable):
            await store.complete(new)
        await store.try_fail(new, "state server down")
        await asyncio.to_thread(start)
        for _ in range(50):
            await store.record_failures()
            if (await store.get(old.ref))["status"] == "completed":
                break
            await asyncio.sleep(0.1)
        assert (await store.require(old.ref))["step"] == 1 and (old.root / "f").read_bytes() == b"old"
    asyncio.run(main())


def test_with_its_memory_full_the_state_server_refuses_saves_and_still_deletes(tmp_path, own_state_server):
    url, _, _ = own_state_server
    store = CheckpointStore(tmp_path, Records(url), "e")

    async def main():
        old = await saved(store)
        await raw_command(url, b"CONFIG", b"SET", b"maxmemory", b"1")
        with pytest.raises(StateRefused):
            await begin(store, "d")
        assert (await store.require(old.ref))["step"] == 1
        assert await store.delete(old.ref) and await store.get(old.ref) is None
        await store.remove_dropped(older_than_s=-1)
        assert not old.root.exists()
    asyncio.run(main())


def test_a_write_whose_answer_is_lost_counts_once(saves, monkeypatch):
    """Each of the save number, begin, complete, TTL and delete: sent, carried out, no answer, sent again."""
    client = asyncio.run(saves.record_store._state._connected())

    class Lossy:
        def __init__(self):
            self.lost = 0

        async def execute_command(self, *args):
            reply = await client.execute_command(*args)
            if args[0] != b"EVAL":
                return reply
            if self.lost % 2 == 0:
                self.lost += 1
                raise StateUnavailable("the answer is lost")
            self.lost += 1
            return reply

    async def main():
        saves.record_store._state._client = lossy = Lossy()
        t = await saved(saves)
        assert (await saves.require(t.ref))["step"] == 1
        assert await saves.set_ttl(t.ref, 60) and await saves.delete(t.ref) and not await saves.delete(t.ref)
        assert lossy.lost == 10 and await saves.remove_dropped(older_than_s=-1) == 1
    asyncio.run(main())


def test_a_save_number_whose_answer_is_lost_is_handed_out_once(saves):
    """Catches a number skipped: the call was carried out, got no answer and was sent again, with another save between."""
    records = saves.record_store
    client = asyncio.run(records._state._connected())
    other = Records(records._state._url)

    class LosesFirst:
        lost, between = False, None

        async def _answer(self, reply):
            if not self.lost:
                self.lost, self.between = True, await other.next_step("m")
                raise StateUnavailable("the answer is lost")
            return reply

        async def execute_command(self, *args):
            return await self._answer(await client.execute_command(*args))

    async def main():
        records._state._client = lossy = LosesFirst()
        assert (await records.next_step("m"), lossy.between, await records.next_step("m")) == (1, 2, 3)
    asyncio.run(main())


def test_the_sweep_keeps_a_checkpoint_saved_or_extended_since_it_read_the_expired_one(saves, monkeypatch):
    async def main():
        for act in ("saved again", "being saved", "extended"):
            t = await saved(saves, act, options=GONE)
            snapshot = await saves.record_store.all_entries("e")
            if act == "extended":      # set_ttl refuses an expired one: the record as a TTL change just before left it
                text = snapshot["m"][t.ref.record_key]
                kept = text.replace(t.record["expires_at"], "2999-01-01T00:00:00+00:00")
                assert await saves.record_store.replace_entry("m", t.ref.record_key, text, kept, engine="e")
            else:
                new = await begin(saves, act)
                if act == "saved again":
                    await saves.complete(new)

            async def stale(engine=None):
                return snapshot
            with monkeypatch.context() as m:
                m.setattr(saves.record_store, "all_entries", stale)
                assert await saves.sweep_expired() == 0
            assert (await saves.get(t.ref))["status"] == ("pending" if act == "being saved" else "completed")
    asyncio.run(main())


def test_the_sweep_goes_on_after_any_error(saves, monkeypatch):
    calls, removals = [], []

    async def removed():
        removals.append(1)

    async def broken():
        calls.append(1)
        raise [CheckpointPending("x"), StateUnavailable("y"), KeyError("z")][len(calls) % 3]

    async def main():
        from tinkercloud.training.checkpoints import store as module
        monkeypatch.setattr(module, "REMOVE_AFTER_S", 0.01)
        monkeypatch.setattr(saves, "record_failures", broken)
        monkeypatch.setattr(saves, "sweep_expired", broken)
        monkeypatch.setattr(saves, "remove_dropped", removed)
        task = asyncio.create_task(saves.sweep_forever())
        await asyncio.sleep(0.3)
        assert len(calls) > 5 and len(removals) > 4 and not task.done()
        task.cancel()
    asyncio.run(main())


@pytest.mark.parametrize("error", [StateUnavailable("no answer"), asyncio.CancelledError()], ids=["no-answer", "cancelled"])
def test_a_begin_that_was_written_without_an_answer_does_not_hold_the_name(saves, monkeypatch, error):
    async def main():
        old = await saved(saves)
        real = saves._change

        async def lost(*args, **kw):
            await real(*args, **kw)
            raise error
        with monkeypatch.context() as m:
            m.setattr(saves, "_change", lost)
            with pytest.raises(type(error)):
                await begin(saves)
        await saves.record_failures()
        assert (await saves.require(old.ref))["step"] == 1
    asyncio.run(main())


def test_the_files_of_a_save_whose_record_a_crash_lost_are_removed(saves, records, state_server):
    async def main():
        t = await begin(saves)
        await raw_command(state_server, b"DEL", b"checkpoints:{m}")
        with pytest.raises(CheckpointNotFound):
            await saves.complete(t)
        await saves.try_fail(t, "x")
        assert await saves.remove_dropped(older_than_s=-1) == 1 and not t.root.exists() and await saves.get(t.ref) is None
    asyncio.run(main())


@pytest.mark.parametrize("then", ["save", "ttl", "delete"])
def test_a_failure_not_recorded_yet_refuses_no_later_request_for_the_name(saves, monkeypatch, then):
    """The state server went away for a moment, and is back before the next pass of the upkeep."""
    async def no_answer(ticket, error):
        raise StateUnavailable("no answer")

    async def main():
        old = await saved(saves)
        new = await begin(saves)
        with monkeypatch.context() as m:
            m.setattr(saves, "fail", no_answer)
            await saves.try_fail(new, "x")
            assert (await saves.get(old.ref))["status"] == "pending"
        if then == "save":
            await saves.complete(await begin(saves))
        else:
            assert await (saves.set_ttl(old.ref, 3600) if then == "ttl" else saves.delete(old.ref))
    asyncio.run(main())


def test_a_failure_the_state_server_refuses_holds_up_no_other(saves, records, monkeypatch):
    """With its memory full it takes the removal of a run, and not the record of a failed save."""
    async def refused(ticket, error):
        raise StateRefused("OOM")

    async def no_answer(run):
        raise StateUnavailable("no answer")

    async def main():
        run = {"training_run_id": "r", "model_id": "r", "created_at": "2026-01-01T00:00:00"}
        await records.save_run("r", run)
        monkeypatch.setattr(saves, "fail", refused)
        await saves.try_fail(await begin(saves), "x")
        with monkeypatch.context() as m:
            m.setattr(saves.record_store, "delete_run", no_answer)
            await saves.drop_run(run)
        await saves.record_failures()
        assert await records.run("r") is None
    asyncio.run(main())
