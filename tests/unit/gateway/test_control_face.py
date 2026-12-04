"""The control face at its boundary: the registered name is one an id can hold; a failed create's row goes
only at its own engine's report, and a sampler is recorded, whichever worker hears it; a registry file another
worker holds is 503, not 500; `open_shared` leaves no file half open."""
import re
import sqlite3

import httpx
import pytest

from training.gateway import app as gateway_app
from training.gateway.app import build_faces, control_face, open_shared
from training.gateway.registry import Registry
from training.gateway.sessions import SessionStore

from .support import API_KEY, Harness, config, run, serve_uds
from .test_registry import GONE, ROW, TABLE
from .test_registry_models import _create


def _engines(registry: Registry) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=control_face(registry, TABLE)), base_url="http://gateway")


def test_a_name_an_id_cannot_hold_is_refused_at_registration():
    """Catches the name check gone from the boundary: `a-b` would mint ids the gateway cannot parse back."""
    async def main():
        registry = Registry()
        async with _engines(registry) as c:
            for name in ("a-b", "Fake", "", "a b", "fake/1"):
                assert (await c.post("/engines/register", json={**ROW, "name": name})).status_code == 422, name
            assert registry.rows() == []
            assert (await c.post("/engines/register", json=ROW)).status_code == 200
    run(main())


def test_a_failed_create_is_dropped_only_by_the_engine_its_row_names(tmp_path):
    """Catches `model_failed` deleting any model for any caller: an unregistered engine, or a registered one
    that is not the row's, gets 404 and the row stays."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                model_id = (await h.post_json("/api/v1/create_model", _create(sid))).json()["model_id"]
                assert (await h.control.delete(f"/engines/other/models/{model_id}")).status_code == 404
                h.store.add_model(sid, "model_other_0123456789abcdef", 1, "fake/tiny", "other")   # another engine's row
                assert (await h.control.delete("/engines/fake/models/model_other_0123456789abcdef")).status_code == 404
                runs = (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"]
                assert runs == [model_id, "model_other_0123456789abcdef"]
                assert (await h.control.delete(f"/engines/fake/models/{model_id}")).status_code == 204
                runs = (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"]
                assert runs == ["model_other_0123456789abcdef"]
        finally:
            await h.close()
    run(main())


def test_a_registry_file_another_worker_holds_is_503(tmp_path):
    """Catches a busy registry answered 500 (a bug) on the control face: register, heartbeat and unregister
    each answer 503 (busy, retry) while another connection holds the file's write lock."""
    async def main():
        registry = Registry(tmp_path / "engines.db")
        registry.register(**ROW)
        registry._conn.execute("PRAGMA busy_timeout=50")   # the 10 s production wait, shortened for the test
        holder = sqlite3.connect(str(tmp_path / "engines.db"), isolation_level=None)
        holder.execute("BEGIN EXCLUSIVE")
        try:
            async with _engines(registry) as c:
                assert (await c.post("/engines/register", json=ROW)).status_code == 503
                assert (await c.post("/engines/fake/heartbeat")).status_code == 503
                assert (await c.delete("/engines/fake", params=GONE)).status_code == 503
        finally:
            holder.execute("ROLLBACK")
            holder.close()
        async with _engines(registry) as c:
            assert (await c.post("/engines/fake/heartbeat")).status_code == 200
        registry.close()
    run(main())


def test_a_failed_create_reported_to_a_worker_that_has_not_refreshed_is_dropped(tmp_path):
    """Catches `model_failed` answering from a stale cache: the engine registered through worker A and
    reports to worker B before B's next refresh; B's 404 reads as "already dropped" to the engine, so the
    row would stay."""
    async def main():
        stale = Registry(tmp_path / "engines.db")   # worker B: read the file before the registration
        Registry(tmp_path / "engines.db").register(**ROW)   # worker A
        faces = build_faces(config(), stale, SessionStore(tmp_path / "sessions.db"))
        sid = faces.gateway.store.create_session([], {}, "test", None)
        faces.gateway.store.add_model(sid, "model_fake_0123456789abcdef", 0, "fake/tiny", "fake")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=faces.control), base_url="http://gateway",
                                     headers={"X-API-Key": API_KEY}) as c:
            assert (await c.delete("/engines/fake/models/model_fake_0123456789abcdef")).status_code == 204
        assert faces.gateway.store.session_of_model("model_fake_0123456789abcdef") is None
    run(main())


def test_a_sampler_reported_to_a_worker_that_has_not_refreshed_is_recorded(tmp_path):
    """Catches `sampler_created` answering from a stale cache: the engine registered through worker A and
    reports its sampler to worker B before B's next refresh; B's 404 fails the engine's sampler creation."""
    async def main():
        stale = Registry(tmp_path / "engines.db")   # worker B: read the file before the registration
        Registry(tmp_path / "engines.db").register(**ROW)   # worker A
        faces = build_faces(config(), stale, SessionStore(tmp_path / "sessions.db"))
        sid = faces.gateway.store.create_session([], {}, "test", None)
        faces.gateway.store.add_model(sid, "model_fake_0123456789abcdef", 0, "fake/tiny", "fake")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=faces.control), base_url="http://gateway",
                                     headers={"X-API-Key": API_KEY}) as c:
            r = await c.post("/engines/fake/samplers", json={
                "sampler_id": "sampler_fake_0123456789abcdef", "model_id": "model_fake_0123456789abcdef",
                "pinned_version": None, "model_path": None, "base_model": "fake/tiny"})
        assert (r.status_code, r.json()) == (200, {"session_id": sid}), r.text
    run(main())


def test_a_store_that_cannot_open_closes_the_registry_opened_before_it(tmp_path, monkeypatch):
    """Catches `open_shared` leaking the registry's connection when the session store fails to open."""
    closed = []

    class Recording(Registry):
        def close(self) -> None:
            closed.append(self.path)
            super().close()
    monkeypatch.setattr(gateway_app, "Registry", Recording)
    cfg = config().replace(("storage", "metadata_dir"), tmp_path)
    (tmp_path / "sessions.db").mkdir()   # a directory where the store's file goes
    with pytest.raises(sqlite3.OperationalError, match=re.escape("unable to open database file")):
        open_shared(cfg)
    assert closed == [tmp_path / "engines.db"]
