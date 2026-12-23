"""The gateway's sessions and models while the state server stops, comes back, loses an answer or is full."""
import asyncio
import itertools
import time
from datetime import datetime, timedelta
from typing import get_args

import orjson
import pytest
from tinkercloud_state_client import StateRefused, StateUnavailable

from training.state import sessions as sessions_module
from training.state.sessions import CreateOutcome, Sampler, SessionGone, SessionStore

from .support import MODEL, Harness, run, serve_uds
from .test_hot_path import PROMPT

CREATE = {"model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}}
SAMPLER_PATH = f"tinker://{MODEL}/sampler_weights/s"


def _paths(h, path):
    return [q for q in h.engine.requests if q["path"] == path]


async def _until(done, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not await done():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


def test_an_outage_expires_no_session(state_server):
    """Catches every session dropped, and its models deleted, when the state server comes back after longer than the
    timeout: no heartbeat could be recorded meanwhile."""
    async def main():
        store = SessionStore(state_server)
        client = store._state
        live = await store.create_session([], {}, "t", None)
        await store.claim_expired(600)
        # 16 s in which nobody listened, after 684 s of silence that counted
        await client.command(b"HINCRBYFLOAT", b"reaper", b"last", b"-16")
        await client.command(b"HINCRBYFLOAT", b"reaper", b"hears_since", b"-5000")
        await client.command(b"ZINCRBY", b"heartbeats", b"-700", live.encode())
        assert (await store.claim_expired(600)).models == [] and await store.get_session(live) is not None
        # the same silence while passes ran: it is the client's
        await client.command(b"HINCRBYFLOAT", b"reaper", b"hears_since", b"-700")
        await store.claim_expired(600)
        assert await store.get_session(live) is None
    run(main())


def test_a_create_answered_while_the_state_server_is_down_is_settled_when_it_is_back(tmp_path, own_state_server):
    """Catches a create left "in progress" for good: every delete of the model 409, and its reap waiting."""
    url, stop, start = own_state_server

    async def main():
        h = Harness(str(tmp_path), storage={"state_url": url})
        store = h.gateway.store
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                h.engine.on_request = lambda q: asyncio.to_thread(stop) if q["path"] == "/api/v1/create_model" else None
                made = await h.post_json("/api/v1/create_model", {"session_id": sid, **CREATE})
                assert made.status_code == 200, made.text
                model_id = made.json()["model_id"]
                assert (await h.post_json("/api/v1/session_heartbeat", {"session_id": sid})).status_code == 503
                h.engine.on_request = None
                await asyncio.to_thread(start)

                async def settled():
                    return not await store.create_pending(model_id)
                await _until(settled)
                assert await store._state.command(b"HGET", f"model:{{{model_id}}}".encode(), b"confirmed") == b"1"
                # a delete whose end is not recorded at once: the engine deletes the model, or has none
                for seq, status in ((0, 200), (1, 404)):
                    if seq:
                        h.engine.on_request = None
                        made = await h.post_json("/api/v1/create_model", {"session_id": sid, **CREATE, "model_seq_id": seq})
                        model_id = made.json()["model_id"]
                        h.engine.gone.add(model_id)
                    h.engine.on_request = lambda q: asyncio.to_thread(stop) if q["path"] == "/api/v1/delete_model" else None
                    gone = await h.post_json("/api/v1/delete_model", {"model_id": model_id})
                    assert gone.status_code == status, gone.text
                    await asyncio.to_thread(start)

                    async def dropped():
                        return await store.session_of_model(model_id) is None
                    await _until(dropped)
        finally:
            await h.close()
    run(main())


def test_a_warm_sampler_and_a_named_model_are_served_while_the_state_server_is_down(tmp_path, own_state_server):
    url, stop, start = own_state_server

    async def main():
        h = Harness(str(tmp_path), storage={"state_url": url})
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                r = await h.post_json("/api/v1/create_sampling_session", {"session_id": sid, "sampling_session_seq_id": 0, "model_path": SAMPLER_PATH})
                sampler_id = r.json()["sampling_session_id"]
                await asyncio.to_thread(stop)
                assert (await h.post_json("/api/v1/asample", {**PROMPT, "sampling_session_id": sampler_id})).status_code == 200
                assert (await h.post_json("/api/v1/optim_step", {"model_id": MODEL})).status_code == 200
                for path, doc in [("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"}),
                                  ("/api/v1/create_model", {"session_id": sid, **CREATE}),
                                  ("/api/v1/optim_step", {"model_id": f"{sid}:train:3"}),
                                  ("/api/v1/asample", {**PROMPT, "sampling_session_id": "not-cached"})]:
                    r = await h.post_json(path, doc)
                    assert r.status_code == 503 and url.split("//")[1] not in r.text, (path, r.text)
                assert _paths(h, "/api/v1/create_model") == []
        finally:
            await h.close()
    run(main())


class _Lossy:
    """Every first send is carried out and its answer lost."""

    def __init__(self, client):
        self._client, self.sends = client, 0

    async def _answer(self, reply):
        self.sends += 1
        if self.sends % 2:
            raise StateUnavailable("the answer is lost")
        return reply

    async def execute_command(self, *args):
        return await self._answer(await self._client.execute_command(*args))


def test_a_write_whose_answer_is_lost_counts_once(state_server):
    """Catches a client id skipped, a create counted twice (it stays in progress for good), a claim nobody holds."""
    async def main():
        store = SessionStore(state_server)
        store._state._client = lossy = _Lossy(await store._state._connected())
        sid = await store.create_session([], {}, "t", None)
        await store.add_sampler(Sampler("s1", sid, MODEL, "fake/tiny", None, None))
        assert [await store.join("s1") for _ in range(3)] == [1, 2, 3]
        request = store.new_create_request()
        assert await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", request) == MODEL
        assert await store.create_pending(MODEL)
        await store.settle_model(MODEL, request, "accepted")
        assert not await store.create_pending(MODEL)
        assert (await store.finish(sid, "success", None)).finish_reason == "success"
        claims = await store.claim_expired(-1)
        assert claims.models == [(f"session {sid} expired", [MODEL])] and claims.stale == []
        await store.release_claim(MODEL, claims.claim)
        assert (await store.claim_expired(-1)).models == claims.models
        await store.remove_model(MODEL, "", True)
        assert (await store.claim_expired(-1)).models == [] and lossy.sends > 20
    run(main())


def test_nothing_is_recorded_under_a_session_that_is_gone(state_server):
    """Catches a sampler key no expiry removes, and a model that is made only to be reaped."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        await store.claim_expired(-1)
        with pytest.raises(SessionGone):
            await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", store.new_create_request())
        with pytest.raises(SessionGone):
            await store.add_sampler(Sampler("s1", sid, MODEL, "fake/tiny", None, None))
        keys = await store._state.command(b"KEYS", b"*")
        assert sorted(keys) == [b"reaper", b"workers"], keys
    run(main())


@pytest.mark.parametrize("path, body", [("/api/v1/create_model", CREATE),
                                        ("/api/v1/load_weights", {"model_seq_id": 0, "path": f"tinker://{MODEL}/weights/s"})],
                         ids=["create", "create-via-load"])
def test_a_client_that_leaves_while_its_create_is_recorded_leaves_none_in_progress(tmp_path, path, body):
    """Catches a create recorded and never settled: its worker lives on, so nothing else ends it. And a create-via-load
    that was never sent but stays listed under its session."""
    async def main():
        h = Harness(str(tmp_path))
        store = h.gateway.store
        real = store.add_model

        async def slow(*args):
            found = await real(*args)
            recorded.set()
            await asyncio.sleep(30)
            return found
        recorded = asyncio.Event()
        store.add_model = slow
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                asked = asyncio.create_task(h.post_json(path, {"session_id": sid, **body}))
                await recorded.wait()
                assert await store._state.command(b"HLEN", b"creates") == 1
                asked.cancel()
                await asyncio.wait([asked])

                async def ended():
                    return await store._state.command(b"HLEN", b"creates") == 0
                await _until(ended)
                assert (await store.get_session(sid)).model_ids == [] and _paths(h, path) == []
        finally:
            await h.close()
    run(main())


def test_two_gateways_on_two_machines_keep_each_others_creates(state_server):
    """Catches a worker judged by this machine's process table: its create in flight on another machine is then taken for
    nobody's, its model is claimed, and the engine's 404 to that delete is read as "gone"."""
    async def main():
        here, there = SessionStore(state_server), SessionStore(state_server)
        sid = await there.create_session([], {}, "t", None)
        create = there.new_create_request()
        await there.add_model(sid, MODEL, 0, "fake/tiny", "fake", None, create)
        assert await here.create_pending(MODEL)
        mine = here.new_create_request()
        await here.add_model(sid, MODEL, 0, "fake/tiny", "fake", None, mine)
        await here.settle_model(MODEL, mine, "refused")
        assert (await here.get_session(sid)).model_ids == [MODEL]
        claims = await here.claim_expired(-1)
        assert claims.models == [] and list(claims.waiting) == [MODEL]
        # `there` is silent for longer than its lease, and then for no longer than an outage lasted
        for hears_since, gone in ((b"0", True), (None, False)):
            await there.listen()
            await here._state.command(b"ZINCRBY", b"workers", b"-31", there._worker.encode())
            if hears_since:
                await here._state.command(b"HSET", b"reaper", b"hears_since", hears_since)
            else:
                await here._state.command(b"HINCRBYFLOAT", b"reaper", b"last", b"-16")
            assert await here.create_pending(MODEL) is not gone
        await there.listen()
        assert await here.create_pending(MODEL)   # it was only slow: its create counts again
        await there.settle_model(MODEL, create, "accepted")
        assert [m for _, m in (await here.claim_expired(-1)).models] == [[MODEL]]
    run(main())


def test_a_refusal_beside_a_dead_workers_create_ends_with_its_lease(state_server):
    """Catches a refused create that holds its model_seq_id until the session ends: 409 for the corrected body."""
    async def main():
        dead, store = SessionStore(state_server), SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        await dead.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", dead.new_create_request())
        resent = store.new_create_request()
        await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", resent)
        await store.settle_model(MODEL, resent, "refused")
        await store.claim_expired(600)
        assert (await store.get_session(sid)).model_ids == [MODEL]   # `dead` may still get another answer
        await store._state.command(b"HSET", b"reaper", b"hears_since", b"0")
        await store._state.command(b"ZINCRBY", b"workers", b"-31", dead._worker.encode())
        await store.listen()   # every worker does, also with the reaper off
        assert (await store.get_session(sid)).model_ids == []
        corrected = store.new_create_request()
        assert await store.add_model(sid, "m2", 0, "fake/tiny", "fake", "h2", corrected) == "m2"
    run(main())


def test_a_model_whose_row_a_crash_took_is_not_deleted(own_state_server):
    """Catches a live model deleted because the state server lost its last second of writes; one whose row was lost at
    another time is still an orphan."""
    url, stop, start = own_state_server

    async def main():
        await SessionStore(url).begin()
        await asyncio.sleep(1.5)
        orphan = time.monotonic()
        await asyncio.sleep(0.2)
        await SessionStore(url).listen()
        live = time.monotonic()
        await asyncio.to_thread(stop)
        await asyncio.to_thread(start)
        store = SessionStore(url)
        await store.listen()
        await asyncio.sleep(0.2)
        after = time.monotonic()
        await asyncio.sleep(0.2)
        t = time.monotonic()
        assert await store.queue_orphans("fake", {"orphan": t - orphan, "live": t - live, "after": t - after}) == ["after", "orphan"]
    run(main())


def test_a_gateway_whose_clock_is_wrong_expires_and_orders_as_the_others(state_server, monkeypatch):
    """Catches a time taken from the gateway's own clock: one an hour ahead drops every session, one behind sorts its
    sessions as old."""
    async def main():
        store = SessionStore(state_server)
        first = await store.create_session([], {}, "t", None)
        await store.claim_expired(600)
        await store._state.command(b"HSET", b"reaper", b"hears_since", b"0")
        real = time.time
        for skew in (3600, -3600):
            monkeypatch.setattr(sessions_module, "datetime", _Skewed.by(skew))
            monkeypatch.setattr(time, "time", lambda: real() + skew)
            assert await store.touch(first) is True
            assert (await store.claim_expired(600)).models == [] and await store.get_session(first) is not None
            newest = await store.create_session([], {}, "t", None)
            assert (await store.list_sessions(10, 0))[0] == newest
            ended = await store.finish(newest, "completed", None)
            assert ended.created_at <= ended.finished_at
            assert abs(datetime.fromisoformat(ended.finished_at).timestamp() - real()) < 60
        monkeypatch.undo()
        assert abs(datetime.fromisoformat((await store.get_session(newest)).created_at).timestamp() - real()) < 60
    run(main())


class _Skewed(datetime):
    skew = 0.0

    @classmethod
    def by(cls, seconds):
        return type("Skewed", (cls,), {"skew": seconds})

    @classmethod
    def now(cls, tz=None):
        return datetime.now(tz) + timedelta(seconds=cls.skew)


def test_a_full_state_server_still_records_heartbeats_and_reaps(own_state_server):
    """Catches a server whose memory never frees again: a refused reaper pass, which is what frees it."""
    url, _, _ = own_state_server

    async def main():
        store = SessionStore(url)
        sid = await store.create_session([], {}, "t", None)
        request = store.new_create_request()
        await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", request)
        await store._state.command(b"CONFIG", b"SET", b"maxmemory", b"1")
        for refused in (store.create_session([], {}, "t", None),
                        store.add_model(sid, "m2", 1, "fake/tiny", "fake", "h", store.new_create_request())):
            with pytest.raises(StateRefused):
                await refused
        await store.settle_model(MODEL, request, "accepted")
        assert await store.create_pending(MODEL) is False   # asked before each delete
        assert await store.touch(sid) is True and (await store.get_session(sid)).model_ids == [MODEL]
        assert (await store.claim_expired(600)).models == []
        assert (await store.claim_expired(-1)).models == [(f"session {sid} expired", [MODEL])]
        assert await store.get_session(sid) is None
        await store.remove_model(MODEL, "", True)
        assert await store._state.command(b"HLEN", b"reaps") == 0
    run(main())


def test_a_reaper_pass_keeps_what_a_dead_worker_may_have_sent(state_server):
    """Catches the row dropped when a resend finds no engine, though the killed worker's create reached it."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        dead, mine = "dead|1", store.new_create_request()
        await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", dead)
        await store.claim_expired(600)
        await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", mine)
        await store.settle_model(MODEL, mine, "not_connected")
        assert (await store.get_session(sid)).model_ids == [MODEL]
        assert (await store.claim_expired(-1)).models != []   # its request holds no reap, and goes with the row
        assert await store._state.command(b"HLEN", b"creates") == 0
    run(main())


def test_the_later_of_two_deletes_gets_the_engines_404(tmp_path):
    """Catches a 409 "a create is in progress", which the SDK retries, when the other delete dropped the row first."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                model_id = (await h.post_json("/api/v1/create_model", {"session_id": sid, **CREATE})).json()["model_id"]
                h.engine.gone.add(model_id)
                h.engine.on_request = lambda q: h.store.remove_model(model_id) if q["path"] == "/api/v1/delete_model" else None
                late = await h.post_json("/api/v1/delete_model", {"model_id": model_id})
                assert late.status_code == 404, late.text
        finally:
            await h.close()
    run(main())


def _stays(ends, via_load):
    """Whether a model's row outlives its create requests, which ended in this order."""
    if "accepted" in ends:
        return True
    released_by = ("refused", "not_submitted") if via_load else ("not_submitted",)
    decisive = [e for e in ends if e == "unanswered" or e in released_by]
    if decisive:
        return decisive[-1] == "unanswered"
    return via_load and "not_connected" in ends


@pytest.mark.parametrize("via_load", [False, True], ids=["create", "create-via-load"])
def test_a_row_stays_only_when_the_engine_may_hold_the_model(state_server, via_load):
    """Catches a row left for good, or a model forgotten, by the order in which up to three resends of a create end."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        wrong = []
        orders = [o for n in (1, 2, 3) for o in itertools.product(get_args(CreateOutcome), repeat=n)]
        for seq, ends in enumerate(orders):
            model_id = f"model_fake_{seq:016x}"
            requests = [store.new_create_request() for _ in ends]
            for request in requests:
                await store.add_model(sid, model_id, seq, "fake/tiny", "fake", None if via_load else "h", request)
            for request, outcome in zip(requests, ends):
                await store.settle_model(model_id, request, outcome)
            stays = await store.session_of_model(model_id) is not None
            if stays != _stays(ends, via_load):
                wrong.append((ends, stays))
        assert wrong == [] and len(orders) == 258
    run(main())


def test_a_create_via_load_that_found_no_engine_keeps_its_row(state_server):
    """Catches a resend that was cancelled taking the row away: the id alone names no engine."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        for outcome in ("not_connected", "not_sent"):
            request = store.new_create_request()
            await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", None, request)
            await store.settle_model(MODEL, request, outcome)
            assert (await store.get_session(sid)).model_ids == [MODEL], outcome
    run(main())


def test_the_gateways_health_time_carries_its_offset(tmp_path):
    """Catches a local time a client in another zone reads hours wrong."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            at = (await h.sdk.get("/health")).json()["timestamp"]
            assert datetime.fromisoformat(at).utcoffset() == timedelta(0)
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("path,body", [("/api/v1/create_model", {"model_seq_id": 0, "base_model": "fake/tiny"}),
                                       ("/api/v1/load_weights", {"model_seq_id": 0, "path": f"tinker://{MODEL}/weights/w", "optimizer": False})])
def test_a_client_that_closes_its_socket_while_its_create_is_recorded_makes_no_model(tmp_path, path, body):
    """Catches a create sent for a client that is gone: over TCP the server cancels nothing, it only answers who asks."""
    async def main():
        h = Harness(str(tmp_path))
        store, socket = h.gateway.store, str(tmp_path / "sdk.sock")
        real, recorded, closed = store.add_model, asyncio.Event(), asyncio.Event()

        async def slow(*args):
            found = await real(*args)
            recorded.set()
            await closed.wait()
            return found
        store.add_model = slow
        try:
            async with serve_uds(h.engine, h.engine_socket), serve_uds(h.app, socket):
                await h.register()
                sid = await h.create_session()
                sent = orjson.dumps({"session_id": sid, **body})
                _, writer = await asyncio.open_unix_connection(socket)
                writer.write(f"POST {path} HTTP/1.1\r\nhost: x\r\nx-api-key: {h.cfg.auth.api_key}\r\n"
                             f"content-type: application/json\r\ncontent-length: {len(sent)}\r\n\r\n".encode() + sent)
                await recorded.wait()
                writer.close()
                await writer.wait_closed()
                await asyncio.sleep(0.2)   # the server reads the end of the connection
                closed.set()

                async def ended():
                    return await store._state.command(b"HLEN", b"creates") == 0
                await _until(ended)
                assert (await store.get_session(sid)).model_ids == [] and _paths(h, path) == []
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("outcome", ["not_sent", "not_connected"])
@pytest.mark.parametrize("other_sent", [False, True])
def test_a_resend_that_reached_no_engine_leaves_a_refused_create_refused(state_server, outcome, other_sent):
    """Catches a refusal such a resend erases: once the first create's worker is gone the session lists a model that was
    never made. And a refusal it restores while another resend may have made the model: that one is then deleted."""
    async def main():
        killed, store = SessionStore(state_server), SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        row = (sid, MODEL, 0, "fake/tiny", "fake", "h")
        refused, left = store.new_create_request(), store.new_create_request()
        await killed.add_model(*row, killed.new_create_request())
        await store.add_model(*row, refused)
        await store.settle_model(MODEL, refused, "refused")
        if other_sent:
            await killed.add_model(*row, killed.new_create_request())
        await store.add_model(*row, left)
        await store.settle_model(MODEL, left, outcome)
        assert (await store.get_session(sid)).model_ids == [MODEL]   # the first create still runs
        await store._state.command(b"DEL", b"workers")
        await store.claim_expired(3600)
        assert (await store.get_session(sid)).model_ids == ([MODEL] if other_sent else [])
    run(main())


@pytest.mark.parametrize("via_load", [False, True], ids=["create", "create-via-load"])
@pytest.mark.parametrize("end", ["unanswered", "its worker dies", "its worker dies first"])
@pytest.mark.parametrize("later", [False, True], ids=["sent before the refused one", "sent after it"])
def test_a_refusal_covers_only_what_it_can_speak_for(state_server, via_load, end, later):
    """Catches a refusal that covers a create sent after it, or one that loses its answer later: the row goes, and the live
    model is deleted. And one that does not cover a create sent before it by a worker that died: a model that was never made
    stays listed. Each settle is sent twice, as after a lost answer."""
    async def main():
        killed, store = SessionStore(state_server), SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        other, refused = killed.new_create_request(), store.new_create_request()

        async def settle(by, request, outcome):
            for _ in range(2):
                await by.settle_model(MODEL, request, outcome)

        async def worker_dies():
            await store._state.command(b"ZREM", b"workers", other.split("|")[0].encode())
        for by, request in [(store, refused), (killed, other)] if later else [(killed, other), (store, refused)]:
            await by.add_model(sid, MODEL, 0, "fake/tiny", "fake", None if via_load else "h", request)
        if end == "its worker dies first":
            await worker_dies()
        await settle(store, refused, "not_submitted")
        if end == "unanswered":
            await settle(killed, other, "unanswered")
        elif end == "its worker dies":
            await worker_dies()
        await store.claim_expired(3600)
        assert (await store.get_session(sid)).model_ids == ([MODEL] if later or end == "unanswered" else [])
    run(main())


def test_the_late_refusal_of_an_older_create_does_not_answer_for_a_newer_one(state_server):
    """Catches a lost answer that any refusal explains away: the newer create made the model, and its row goes."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        older, newer = store.new_create_request(), store.new_create_request()
        for request in (older, newer):
            await store.add_model(sid, MODEL, 0, "fake/tiny", "fake", "h", request)
        await store.settle_model(MODEL, newer, "unanswered")
        await store.settle_model(MODEL, older, "not_submitted")
        assert (await store.get_session(sid)).model_ids == [MODEL]
    run(main())
