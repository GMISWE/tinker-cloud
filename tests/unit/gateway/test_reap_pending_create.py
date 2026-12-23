"""A reap waits while a running worker's create request for the model has no answer: the engine has
not seen the id yet, and its 404 to the reap's delete would read as "gone" while the create is still
on its way. A dead worker's request holds nothing."""
import logging

import pytest

from training.state.sessions import SessionGone

from training.config import EngineEntry, EnginesTable
from .sync_store import SessionStore, age, raw

from .support import Harness, run, serve_uds
from .test_model_requests import MODEL, _send, _worker


def test_a_model_whose_create_has_no_answer_is_not_claimed_until_it_has(tmp_path):
    """Claimed at once, the reap's delete overtakes the create, gets 404, drops the row, and the create
    then makes a model nothing frees."""
    store = SessionStore(tmp_path / "sessions.db")
    sid = store.create_session([], {}, "t", None)
    store.add_model(sid, MODEL, 0, "fake/tiny", "fake")   # this process forwarded the create; no answer yet
    assert store.claim_expired(-1) == []
    assert store.claim_expired(-1, lease_s=0) == []        # no lease ends the wait
    store.settle_model(MODEL, True)
    assert store.claim_expired(-1) == [(f"session {sid} expired", [MODEL])]
    store.close()


def test_a_dead_worker_s_unanswered_create_does_not_hold_the_reap(tmp_path):
    """A liveness check that counts every pending row, the dead worker's too, never reaps this model."""
    path = tmp_path / "sessions.db"
    store = SessionStore(path)
    sid = store.create_session([], {}, "t", None)
    dead = _worker(path, sid)
    _send(dead, "exit")
    assert dead.wait(timeout=30) == 0
    age(31, *(w.decode() for w in raw(b"ZRANGE", b"workers", b"0", b"-1")))
    assert store.claim_expired(-1) == [(f"session {sid} expired", [MODEL])]
    store.close()


def test_a_client_delete_while_the_create_has_no_answer_is_refused_409_and_not_forwarded(tmp_path):
    """Forwarded, the delete overtakes its create and the engine's 404 leaves the client believing the model
    gone while the create then makes it; the SDK retries a 409."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                h.engine.gone.add(MODEL)
                h.store.add_model(sid, MODEL, 0, "fake/tiny", "fake")   # a create this process forwarded, no answer yet
                refused = await h.post_json("/api/v1/delete_model", {"model_id": MODEL})
                assert refused.status_code == 409 and "a create is in progress" in refused.json()["error"], refused.text
                assert [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"] == []
                assert h.store.session_of_model(MODEL) == sid
                h.store.settle_model(MODEL, True)
                assert (await h.post_json("/api/v1/delete_model", {"model_id": MODEL})).status_code == 404
                assert h.store.session_of_model(MODEL) is None
        finally:
            await h.close()
    run(main())


# two engines: with one, an unrecorded create-via-load id goes to it (a model an earlier release dropped)
TWO = EnginesTable(entries=[EngineEntry(name="fake", backend="fake", base_models=["fake/tiny"]),
                            EngineEntry(name="other", backend="fake", base_models=["fake/other"])])


def test_a_client_delete_of_an_unrecorded_create_via_load_id_is_404_and_reaches_no_engine(tmp_path):
    """A create-via-load id names no engine; without the gateway's record of its load no engine holds it,
    so the gateway answers and sends nothing."""
    async def main():
        h = Harness(str(tmp_path), engines=TWO)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                await h.create_session()
                r = await h.post_json("/api/v1/delete_model", {"model_id": MODEL})
                assert r.status_code == 404 and MODEL in r.json()["error"], r.text
                assert [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"] == []
        finally:
            await h.close()
    run(main())


def test_a_reap_delete_sent_while_the_create_had_no_answer_keeps_the_record_after_it_settles(tmp_path):
    """The create is answered between the engine's 404 and the gateway's reading of it: read only after
    the answer, the 404 drops the row of a model that is about to exist."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                h.engine.gone.add(MODEL)
                h.store.add_model(sid, MODEL, 0, "fake/tiny", "fake")
                h.engine.on_request = lambda _q: h.store.settle_model(MODEL, True)   # answered before the 404 arrives
                await h.gateway.free_model(MODEL, "test")
                assert [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"] != []
                assert h.store.session_of_model(MODEL) == sid
        finally:
            await h.close()
    run(main())


def test_a_model_recorded_after_its_session_was_reaped_is_reaped(tmp_path):
    """decide saw the session, another worker's claim deleted it, then add_model wrote the row: with no
    session the row is never reaped."""
    store = SessionStore(tmp_path / "sessions.db")
    sid = store.create_session([], {}, "t", None)
    assert store.claim_expired(-1) == []                   # the session goes, with no model yet
    with pytest.raises(SessionGone):
        store.add_model(sid, MODEL, 0, "fake/tiny", "fake")   # the late write
    store.close()


def test_a_reap_that_waits_on_a_create_says_so(tmp_path, caplog):
    """A hung forward logs nothing else: no deadline ends it."""
    h = Harness(str(tmp_path), session_timeout_s=-1)
    store = h.store
    sid = store.create_session([], {}, "t", None)
    store.add_model(sid, MODEL, 0, "fake/tiny", "fake")
    with caplog.at_level(logging.WARNING, logger="training.gateway.app"):
        run(h.gateway.claim_expired())
    assert any(MODEL in r.getMessage() and "waits" in r.getMessage() for r in caplog.records)
    store.close()
