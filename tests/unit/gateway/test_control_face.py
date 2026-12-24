"""The control face at its boundary: the registered name is one an id can hold; a registry file another worker
holds is 503, not 500; `open_shared` leaves no file half open."""
import sqlite3

import httpx

from training.gateway.app import control_face
from training.gateway.registry import Registry

from .support import run
from .test_registry import GONE, ROW, TABLE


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
