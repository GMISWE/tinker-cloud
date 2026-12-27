"""storage.sample_futures: in-memory sample futures, per-session cursor log, TTLs, cancel."""
import asyncio

import pytest

from tinkercloud.training.storage import sample_futures as sf
from tinkercloud.training.storage.sample_futures import SampleFutureStore
from tinkercloud.training.storage.futures import DuplicateSeqId


def _reg(store, rid, session="sess", seq=None, model="m"):
    return store.register(rid, "asample", model, session, seq, {})


def test_register_complete_fail_and_done_event():
    s = SampleFutureStore()
    assert _reg(s, "r1", seq=1) == "r1"
    fut = s.get("r1")
    assert fut.status == "pending" and not fut.done.is_set() and fut.session == ("sess", 0)
    s.complete("r1", {"sequences": []}, b"proto")
    assert fut.status == "completed" and fut.done.is_set() and fut.payload_size == 5
    _reg(s, "r2", seq=2)
    s.fail("r2", "boom")
    assert s.get("r2").status == "failed" and s.get("r2").error == "boom"
    s.complete("r2", {}, b"")   # terminal is terminal
    assert s.get("r2").status == "failed"


def test_seq_id_retry_returns_the_owner():
    s = SampleFutureStore()
    assert _reg(s, "r1", seq=7) == "r1"
    assert _reg(s, "r9", seq=7) == "r1"          # retry: same owner, no second future
    assert s.get("r9") is None
    assert _reg(s, "r3", session="other", seq=7) == "r3"   # seq_ids are per session
    assert _reg(s, "r4", session=None, seq=None) == "r4"   # no session: no idempotency, no log


def test_clone_id_comes_from_the_seq_id_block():
    s = SampleFutureStore()
    _reg(s, "r1", seq=3_000_000_005)
    assert s.get("r1").session == ("sess", 3)
    assert sf.clone_of(None) == 0


def test_another_operation_cannot_claim_a_sample_sequence():
    """The operation counts even when the payload digest matches."""
    s = SampleFutureStore()
    _reg(s, "first", seq=0)
    with pytest.raises(DuplicateSeqId, match="different operation") as refused:
        s.register("second", "sample", "m", "sess", 0, {})
    assert (refused.value.request_id, refused.value.status) == ("first", "pending")
    assert s.get("second") is None


def test_a_failed_samples_payload_is_compared_canonically_on_retry():
    """A failed owner still compares payloads; dictionary insertion order does not change identity."""
    s = SampleFutureStore()
    s.register("first", "asample", "m", "sess", 0, {"prompt": [1], "num_samples": 1})
    s.fail("first", "failed")
    assert s.register("retry", "asample", "m", "sess", 0, {"num_samples": 1, "prompt": [1]}) == "first"
    with pytest.raises(DuplicateSeqId, match="different payload") as refused:
        s.register("other", "asample", "m", "sess", 0, {"prompt": [2], "num_samples": 1})
    assert (refused.value.request_id, refused.value.status) == ("first", "failed")


@pytest.mark.parametrize("erase", ["release", "sweep"])
def test_erasing_a_sample_also_erases_its_sequence_identity(erase):
    """Neither explicit acknowledgement nor TTL expiry may retain the erased owner's sequence."""
    s = SampleFutureStore()
    _reg(s, "first", seq=0)
    s.complete("first", {}, b"p")
    if erase == "release":
        s.release(("sess", 0), ["first"])
    else:
        s.sweep(now=s.get("first").completed_at + sf.COMPLETED_TTL_S + 1)
    assert not s._by_seq
    assert s.register("next", "asample", "m", "sess", 0, {"prompt": [9]}) == "next"


def test_poll_cursor_ack_and_lost_response_replay():
    async def main():
        s = SampleFutureStore()
        for i in range(3):
            _reg(s, f"r{i}", seq=i)
        s.complete("r0", {}, b"aa")
        s.fail("r1", "x")
        s.complete("r2", {}, b"cccc")
        key = ("sess", 0)
        entries, cursor = await s.poll(key, 0, 0.01)
        assert [e[0] for e in entries] == ["r0", "r1", "r2"] and cursor == 3
        assert entries[0][1:] == ("finished", 2) and entries[1][1:] == ("failed", None)
        # lost response: the same prev_cursor returns the same batch
        entries, cursor = await s.poll(key, 0, 0.01)
        assert [e[0] for e in entries] == ["r0", "r1", "r2"] and cursor == 3
        # client advanced to 2: entries 0 and 1 are acknowledged and dropped
        entries, cursor = await s.poll(key, 2, 0.01)
        assert [e[0] for e in entries] == ["r2"] and cursor == 3
        entries, _ = await s.poll(key, 0, 0.01)
        assert [e[0] for e in entries] == ["r2"]   # trimmed entries do not come back
        # nothing new: waits, then returns empty with the cursor unchanged
        entries, cursor = await s.poll(key, 3, 0.02)
        assert entries == [] and cursor == 3
    asyncio.run(main())


def test_poll_wakes_on_completion():
    async def main():
        s = SampleFutureStore()
        _reg(s, "r1", seq=1)
        waiter = asyncio.create_task(s.poll(("sess", 0), 0, 5.0))
        await asyncio.sleep(0.01)
        s.complete("r1", {}, b"p")
        entries, cursor = await asyncio.wait_for(waiter, 1.0)
        assert [e[0] for e in entries] == ["r1"] and cursor == 1
    asyncio.run(main())


def test_sweep_between_release_and_the_next_sample_wakes_the_waiting_poll():
    """Dropping the idle log left the poll waiting on an event the next completion never set."""
    async def main():
        s = SampleFutureStore()
        key = ("sess", 0)
        _reg(s, "first", seq=1)
        s.complete("first", {}, b"p")
        _, cursor = await s.poll(key, 0, 0)
        s.release(key, ["first"])
        waiter = asyncio.create_task(s.poll(key, cursor, 5))
        await asyncio.sleep(0)
        s.sweep()
        _reg(s, "next", seq=2)
        s.complete("next", {}, b"pp")
        assert await asyncio.wait_for(waiter, 1) == ([("next", "finished", 2)], 2)
    asyncio.run(main())


def test_cancelling_one_poll_does_not_detach_another_or_keep_the_log_forever():
    async def main():
        s = SampleFutureStore()
        polls = [asyncio.create_task(s.poll(("sess", 0), 0, 5)) for _ in range(2)]
        await asyncio.sleep(0)
        for poll, remaining in zip(polls, (1, 0)):
            poll.cancel()
            with pytest.raises(asyncio.CancelledError):
                await poll
            s.sweep()
            assert s.stats()["sessions"] == remaining
    asyncio.run(main())


def test_client_ahead_of_a_restarted_server_is_renumbered():
    async def main():
        s = SampleFutureStore()
        _reg(s, "r1", seq=41)
        s.complete("r1", {}, b"p")
        entries, cursor = await s.poll(("sess", 0), 40, 0.01)   # SDK cursor from before our restart
        assert [e[0] for e in entries] == ["r1"] and cursor == 41
    asyncio.run(main())


@pytest.mark.parametrize("count", [1, 2], ids=["cursor-at-end", "cursor-inside-log"])
def test_restart_cursor_does_not_ack_new_completions(count):
    async def main():
        key = ("sess", 0)
        before = SampleFutureStore()
        _reg(before, "old", seq=1)
        before.complete("old", {}, b"p")
        assert await before.poll(key, 0, 0) == ([("old", "finished", 1)], 1)

        after = SampleFutureStore()
        request_ids = [f"r{i}" for i in range(2, 2 + count)]
        for seq, rid in enumerate(request_ids, start=2):
            _reg(after, rid, seq=seq)
            after.complete(rid, {}, b"p")
        expected = [(rid, "finished", 1) for rid in request_ids]
        assert await after.poll(key, 1, 0) == (expected, 1 + count)
        assert await after.poll(key, 1, 0) == (expected, 1 + count)
        assert await after.poll(key, 1 + count, 0) == ([], 1 + count)
    asyncio.run(main())


def test_cancel_pending_and_terminal():
    async def main():
        s = SampleFutureStore()
        _reg(s, "r1", seq=1)
        started = asyncio.Event()

        async def slow():
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(slow())
        s.attach_task("r1", task)
        await started.wait()
        assert s.cancel("r1") is True
        await asyncio.sleep(0)
        assert task.cancelled() and s.get("r1").status == "failed"
        assert s.cancel("r1") is False
        with pytest.raises(KeyError):
            s.cancel("nope")
        _reg(s, "r2", seq=2, model="gone")
        _reg(s, "r3", seq=3, model="kept")
        assert s.cancel_model("gone") == 1
        assert s.get("r2").status == "failed" and "deleted" in s.get("r2").error
        assert s.get("r3").status == "pending"
        assert s.get("r1").error == "cancelled by client"
    asyncio.run(main())


def test_sweep_ttls():
    s = SampleFutureStore()
    t0 = 1000.0
    _reg(s, "pending", seq=1)
    s.get("pending").created_at = t0
    _reg(s, "done", seq=2)
    s.complete("done", {}, b"p")
    s.get("done").completed_at = t0
    _reg(s, "taken", seq=3)
    s.complete("taken", {}, b"p")
    s.get("taken").completed_at = t0
    s.mark_retrieved("taken")
    s.get("taken").retrieved_at = t0
    assert s.sweep(now=t0 + 100) == 0
    assert s.sweep(now=t0 + sf.RETRIEVED_TTL_S + 1) == 1 and s.get("taken") is None
    assert s.sweep(now=t0 + sf.COMPLETED_TTL_S + 1) == 1 and s.get("done") is None
    # a stuck pending sample is FAILED (logged, done set), not dropped; it ages out afterwards
    assert s.sweep(now=t0 + sf.PENDING_TTL_S + 1) == 0
    stuck = s.get("pending")
    assert stuck.status == "failed" and stuck.done.is_set() and "pending longer" in stuck.error
    stuck.completed_at = t0
    assert s.sweep(now=t0 + sf.COMPLETED_TTL_S + 1) == 1 and s.get("pending") is None
    assert s.stats()["total"] == 0 and s.stats()["sessions"] == 0
    assert _reg(s, "again", seq=2) == "again"   # a swept owner no longer claims the seq_id


def test_cursor_survives_log_drop_and_expired_entries_trim_from_the_left():
    async def main():
        s = SampleFutureStore()
        key = ("sess", 0)
        _reg(s, "r1", seq=1)
        s.complete("r1", {}, b"p")
        entries, cursor = await s.poll(key, 0, 0.01)      # SDK now holds cursor 1, then idles (no ack poll)
        assert cursor == 1
        s.mark_retrieved("r1")
        s.get("r1").retrieved_at = 0.0
        assert s.sweep(now=sf.RETRIEVED_TTL_S + 1) == 1     # r1 gone -> log dropped
        assert s.stats()["sessions"] == 0
        # next sample recreates the log; it must continue from cursor 1, not restart at 0
        _reg(s, "r2", seq=2)
        s.complete("r2", {}, b"q")
        entries, cursor = await s.poll(key, 1, 0.01)
        assert [e[0] for e in entries] == ["r2"] and cursor == 2
        # expired entries are trimmed from the left even without an ack
        _reg(s, "r3", seq=3)
        s.complete("r3", {}, b"r")
        s.get("r2").completed_at = 0.0
        s.sweep(now=sf.COMPLETED_TTL_S + 1)                 # r2 expires, r3 stays
        entries, cursor = await s.poll(key, 1, 0.01)
        assert [e[0] for e in entries] == ["r3"] and cursor == 3
    asyncio.run(main())


def test_release_frees_only_finished_samples_of_the_polled_session():
    s = SampleFutureStore()
    _reg(s, "done", seq=1)
    s.complete("done", {"sequences": []}, b"p")
    _reg(s, "pending", seq=2)
    _reg(s, "other", session="elsewhere", seq=1)
    s.complete("other", {"sequences": []}, b"p")
    key = s.get("done").session   # SampleFutureStore.get, not dict.get
    assert s.release(key, ["done", "pending", "other", "never-seen"]) == 1
    assert s.get("done") is None                 # freed
    assert s.get("pending").status == "pending"  # still running: kept
    assert s.get("other") is not None            # another session's: kept
