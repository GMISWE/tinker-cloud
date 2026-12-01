"""Each reaper pass reads the engine's models and queues those no gateway row names; a later pass
deletes them as it deletes any reaped model. An engine model older than the store is left alone."""
import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import orjson

from training.gateway.sessions import SessionStore

from .support import API_KEY, Harness, run, serve_uds

ORPHAN = "model_fake_00000000000000aa"
OLD = "model_fake_00000000000000bb"
KEPT = "model_fake_00000000000000cc"


def _later(minutes: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def _deletes(h: Harness):
    return [orjson.loads(q["body"])["model_id"] for q in h.engine.requests if q["path"] == "/api/v1/delete_model"]


async def _passes(h: Harness, n: int) -> None:
    for _ in range(n):
        await asyncio.sleep(h.cfg.session_reap_interval_s)


def _harness(tmp_path) -> Harness:
    h = Harness(str(tmp_path))
    h.cfg.session_timeout_s = 3600          # no session expires: only orphans are reaped
    h.cfg.session_reap_interval_s = 0.05
    return h


def test_an_engine_model_no_row_names_is_deleted_and_one_older_than_the_store_is_not(tmp_path):
    """A model made around the gateway, or whose row a reap dropped on a 404 its create then overtook,
    holds its GPUs until the engine restarts; one older than the store may belong to a store that was
    lost, and is not touched."""
    async def main():
        h = _harness(tmp_path)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                kept = (await h.post_json("/api/v1/create_model", {
                    "session_id": sid, "model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2},
                    "optimizer_config": {"type": "adamw"}})).json()["model_id"]
                h.engine.model_ids = [kept, ORPHAN, OLD]
                h.engine.created_at = {kept: _later(0), ORPHAN: _later(1), OLD: _later(-60)}

                def on_delete(request):   # as the engine does: a deleted model leaves its list
                    if request["path"] == "/api/v1/delete_model":
                        gone = orjson.loads(request["body"])["model_id"]
                        h.engine.model_ids.remove(gone)
                        del h.engine.created_at[gone]

                h.engine.on_request = on_delete
                await h.gateway.start()
                await _passes(h, 6)
                assert _deletes(h) == [ORPHAN], _deletes(h)
                assert h.store.model_ids() == [kept]
        finally:
            await h.close()
    run(main())


def test_a_create_recorded_after_the_engine_list_was_read_is_not_an_orphan(tmp_path):
    """The gateway writes a model's row before it forwards the create; reading the store before the
    engine's list would see the model on the engine and not its row, and delete a live create."""
    async def main():
        h = _harness(tmp_path)
        sid = h.store.create_session([], {}, "t", None)

        def on_health(request):
            if request["path"] == "/health" and request["headers"].get("x-api-key") == API_KEY:
                h.engine.model_ids, h.engine.created_at = [KEPT], {KEPT: _later(1)}
                if KEPT not in h.store.model_ids():   # recorded while the engine's answer is on its way
                    h.store.add_model(sid, KEPT, 0, "fake/tiny", "fake")
                    h.store.settle_model(KEPT, True)

        h.engine.on_request = on_health
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                await h.gateway.start()
                await _passes(h, 6)
                assert _deletes(h) == []
                assert h.store.model_ids() == [KEPT]
        finally:
            await h.close()
    run(main())


def test_a_store_from_before_reasons_keeps_its_queued_reaps(tmp_path):
    """The old queue lived in model_reaps(model_id, session_id, claimed_at); its rows must still be
    claimed, under their session, after the table is rebuilt."""
    path = tmp_path / "sessions.db"
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE model_reaps (model_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, claimed_at TEXT)")
    conn.execute("INSERT INTO model_reaps VALUES (?, ?, NULL)", (ORPHAN, "s1"))
    conn.commit()
    conn.close()
    store = SessionStore(path)
    assert store.claim_expired(3600) == [("session s1 expired", [ORPHAN])]
    store.close()
    tables = {r[0] for r in sqlite3.connect(str(path)).execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "model_reaps" not in tables and "reaps" in tables


def test_the_store_s_birth_survives_a_reopen(tmp_path):
    """Recorded again at each open, the birth would move past every engine model, and no orphan made
    before the gateway's last restart would ever be queued."""
    path = tmp_path / "sessions.db"
    first = SessionStore(path)
    first.close()
    between = datetime.now(timezone.utc).isoformat()   # a model the engine made while no worker had the file open
    second = SessionStore(path)
    assert second.queue_orphans("fake", {ORPHAN: between}) == [ORPHAN]
    second.close()


def test_the_sdk_sees_no_creation_times_without_the_key(tmp_path):
    """The gateway asks the engine with its own key, so the engine's answer carries the times for every
    caller unless the gateway blanks them, as it blanks the model ids."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                h.engine.model_ids, h.engine.created_at = [ORPHAN], {ORPHAN: _later(0)}
                assert (await h.sdk.get("/health")).json()["model_created_at"] is None
                keyed = await h.sdk.get("/health", headers={"X-API-Key": h.cfg.auth.api_key})
                assert keyed.json()["model_created_at"] == h.engine.created_at
        finally:
            await h.close()
    run(main())

