"""Register, heartbeat, unregister on the control face; a name outside the engines table is refused; the SDK
face answers 503 while no engine is registered; a registration is shared through the file with another worker's
registry."""
import asyncio
import time

import httpx
import orjson

from training.config import EngineEntry, EnginesTable
from training.gateway.app import control_face
from training.gateway.registry import Registry

from .support import Harness, run, serve_uds


def _engines(registry: Registry) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=control_face(registry, TABLE)), base_url="http://gateway")


TABLE = EnginesTable(entries=[EngineEntry(name="fake", backend="fake", base_models=["fake/tiny"]),
                              EngineEntry(name="other", backend="fake", base_models=["fake/other"])])
ROW = {"name": "fake", "backend": "fake", "gpus": [0, 1], "socket": "/tmp/fake.sock", "pid": 7, "base_model_sampling": False,
       "supported_models": []}
GONE = {"socket": ROW["socket"]}   # an unregister names the registration it ends


def test_register_list_heartbeat_unregister():
    async def main():
        registry = Registry()
        async with _engines(registry) as c:
            assert (await c.get("/engines")).json() == {"engines": []}
            r = await c.post("/engines/register", json=ROW)
            assert r.status_code == 200 and r.json() == {"state": "UP"}
            rows = (await c.get("/engines")).json()["engines"]
            assert len(rows) == 1 and rows[0]["name"] == "fake" and rows[0]["state"] == "UP"
            assert rows[0]["pid"] == 7 and rows[0]["gpus"] == [0, 1] and rows[0]["socket"] == "/tmp/fake.sock"
            assert rows[0]["heartbeat_age_s"] < 1.0
            registry._conn.execute("UPDATE engines SET last_heartbeat = last_heartbeat - 10")   # an engine that went quiet
            registry.refresh()
            assert (await c.get("/engines")).json()["engines"][0]["heartbeat_age_s"] >= 10
            assert (await c.post("/engines/fake/heartbeat")).status_code == 200
            assert (await c.get("/engines")).json()["engines"][0]["heartbeat_age_s"] < 1.0
            assert (await c.post("/engines/ghost/heartbeat")).status_code == 404
            assert (await c.delete("/engines/fake", params={"socket": "/tmp/earlier.sock"})).status_code == 404
            assert (await c.delete("/engines/fake", params=GONE)).status_code == 204
            assert (await c.get("/engines")).json() == {"engines": []}
            assert (await c.delete("/engines/fake", params=GONE)).status_code == 404
            assert (await c.get("/engines/fake")).status_code == 405   # the path is unregister's, a DELETE
    run(main())


def test_a_second_engine_registers_beside_the_first_and_a_new_pid_replaces_the_old_row():
    dropped = []
    registry = Registry()
    registry.on_drop(dropped.append)
    registry.register(**ROW)
    other = registry.register(**{**ROW, "name": "other", "socket": "/tmp/other.sock"})
    row = registry.register(**{**ROW, "pid": 8})
    assert row.pid == 8 and [r.pid for r in dropped] == [7]
    assert registry.get("fake") == row and registry.get("other") == other
    assert registry.first_up() == row   # first by name
    registry.unregister("fake", ROW["socket"])
    assert [r.pid for r in dropped] == [7, 8] and registry.first_up() == other


def test_down_belongs_to_the_registration_whose_socket_refused():
    """mark_down of an earlier start leaves the newer registration UP; registering again clears DOWN."""
    registry = Registry()
    first = registry.register(**ROW)
    registry.register(**{**ROW, "socket": "/tmp/fake.2.sock", "pid": 8})
    registry.mark_down(first)   # a late refusal on the earlier start's socket
    assert registry.get("fake").up and registry.first_up().pid == 8
    registry.mark_down(registry.get("fake"))
    assert not registry.get("fake").up and registry.first_up() is None
    assert registry.get("fake").as_dict(time.time())["state"] == "DOWN"
    assert registry.register(**{**ROW, "socket": "/tmp/fake.3.sock", "pid": 9}).up


def test_a_registration_reaches_another_worker_on_its_refresh(tmp_path):
    """Two registries over one file stand in for two gateway workers."""
    a, b = Registry(tmp_path / "engines.db"), Registry(tmp_path / "engines.db")
    dropped = []
    b.on_drop(dropped.append)
    a.register(**ROW)
    assert b.get("fake") is None
    b.refresh()
    assert b.get("fake") is not None and b.get("fake").pid == 7
    a.heartbeat("fake")
    a.register(**{**ROW, "pid": 9})
    b.refresh()
    assert [r.pid for r in dropped] == [7] and b.get("fake").pid == 9
    a.mark_down(a.get("fake"))
    b.refresh()
    assert not b.get("fake").up   # DOWN reaches the other worker through the file
    a.unregister("fake", ROW["socket"])
    b.refresh()
    assert [r.pid for r in dropped] == [7, 9] and b.get("fake") is None


def test_bad_registration_is_422():
    """A malformed row is refused by the request model (422) before it reaches the registry."""
    async def main():
        async with _engines(Registry()) as c:
            assert (await c.post("/engines/register", content=b"nope")).status_code == 422
            assert (await c.post("/engines/register", json={"name": "fake"})).status_code == 422
            assert (await c.post("/engines/register", json={**ROW, "gpus": "0,1"})).status_code == 422
            assert (await c.post("/engines/register", json={**ROW, "gpus": ["0"]})).status_code == 422
            assert (await c.post("/engines/register", json={**ROW, "base_model_sampling": "no"})).status_code == 422   # a lax bool would read "no" as False
            r = await c.post("/engines/register", json={**ROW, "gpus": None})   # not stated
            assert r.status_code == 200 and (await c.get("/engines")).json()["engines"][0]["gpus"] is None
            assert (await c.delete("/engines/fake", params=GONE)).status_code == 204
            r = await c.post("/engines/register", json={**ROW, "name": "other"})
            assert r.status_code == 200
            r = await c.post("/engines/register", json={**ROW, "name": "ghost"})
            assert r.status_code == 409 and "not in the engines table" in r.json()["error"], r.text
            r = await c.post("/engines/register", json={**ROW, "backend": "automodel"})
            assert r.status_code == 409 and "the table gives it 'fake'" in r.json()["error"], r.text
    run(main())


def test_sdk_face_is_503_until_an_engine_registers_and_again_after_it_leaves(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            r = await h.post("/api/v1/create_model", orjson.dumps({"session_id": "s"}))
            assert r.status_code == 503 and r.json()["error"] == "no engine registered", r.text
            assert r.json()["path"] == "/api/v1/create_model"
            assert (await h.sdk.get("/health")).status_code == 200   # the gateway's own health
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                t0 = time.monotonic()
                r = await h.post("/api/v1/create_model", orjson.dumps({"session_id": "s"}))
                assert r.status_code == 200 and time.monotonic() - t0 < 1.0
                assert (await h.sdk.get("/health")).status_code == 200
                assert (await h.control.delete("/engines/fake", params={"socket": h.engine_socket})).status_code == 204
                t0 = time.monotonic()
                r = await h.post("/api/v1/create_model", orjson.dumps({"session_id": "s"}))
                assert r.status_code == 503 and time.monotonic() - t0 < 1.0
                await asyncio.sleep(0)   # the dropped engine's client closes in its own task
        finally:
            await h.close()
    run(main())


def test_unregister_on_a_worker_that_never_cached_the_row_returns_it(tmp_path):
    """The DELETE takes effect in the file whichever worker serves it; the row comes from the file, not the cache."""
    a, b = Registry(tmp_path / "engines.db"), Registry(tmp_path / "engines.db")
    a.register(**ROW)
    row = b.unregister("fake", ROW["socket"])
    assert row is not None and row.pid == ROW["pid"] and row.gpus == ROW["gpus"]
    assert a.unregister("fake", ROW["socket"]) is None
    a.refresh()
    assert a.rows() == []


def test_a_file_without_the_base_model_sampling_column_gains_it(tmp_path):
    import sqlite3
    path = tmp_path / "engines.db"
    old = sqlite3.connect(str(path))
    old.execute("""CREATE TABLE engines (
        name TEXT PRIMARY KEY, backend TEXT NOT NULL, gpus TEXT, socket TEXT NOT NULL, pid INTEGER NOT NULL,
        registered_at REAL NOT NULL, last_heartbeat REAL NOT NULL)""")
    old.execute("INSERT INTO engines VALUES ('fake', 'fake', NULL, '/tmp/fake.sock', 7, 0.0, 0.0)")
    old.commit()
    old.close()
    registry = Registry(path)
    assert registry.get("fake").base_model_sampling is False   # the old row reads as not declared
    row = registry.register(**{**ROW, "base_model_sampling": True})
    assert row.base_model_sampling is True and Registry(path).get("fake").base_model_sampling is True
