"""An engine that is gone: one whose socket refuses holds no name while the table is unset, and a model whose
engine unregistered leaves the reap queue on its first reap."""
import contextlib
import os

from training.gateway.registry import Registry
from training.gateway.sessions import SessionStore

from .support import Harness, run, serve_uds
from .test_engine_table import _null_engine_store


def _create(session_id: str) -> dict:
    return {"session_id": session_id, "model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2},
            "optimizer_config": {"type": "adamw"}}


async def _admits_beta_beside_dead_alpha(h: Harness, tmp: str, mark_down_first: bool) -> None:
    alpha, beta = os.path.join(tmp, "alpha.1.sock"), os.path.join(tmp, "beta.1.sock")
    async with serve_uds(h.engine, alpha):
        assert (await h.register("alpha", alpha)).status_code == 200
    assert [(e.name, e.up) for e in h.registry.rows()] == [("alpha", True)]   # gone, never unregistered
    if mark_down_first:
        h.registry.mark_refusing_down()
        assert [(e.name, e.up) for e in h.registry.rows()] == [("alpha", False)]
    async with serve_uds(h.engine, beta):
        r = await h.register("beta", beta)
        assert r.status_code == 200, r.text
        assert sorted((e.name, e.up) for e in h.registry.rows()) == [("alpha", False), ("beta", True)]
        sid = await h.create_session()
        r = await h.post_json("/api/v1/create_model", _create(sid))
        assert r.status_code == 200 and r.json()["model_id"].startswith("model_beta_"), r.text


def test_without_a_table_an_engine_whose_socket_refuses_holds_no_name(tmp_path):
    """Catches a crashed engine's row (UP, never unregistered) refusing every later name with 409, forever: the
    registration client treats a 4xx as final, so the new engine runs unregistered."""
    async def main():
        h = Harness(str(tmp_path), engines=None)
        try:
            await _admits_beta_beside_dead_alpha(h, str(tmp_path), mark_down_first=False)
        finally:
            await h.close()
    run(main())


def test_without_a_table_a_down_engine_holds_no_name_and_routes_nothing(tmp_path):
    """Catches a DOWN row that blocks a new name, and the one-engine route picking the DOWN row it sorts or
    reads first, so creates go to the dead engine."""
    async def main():
        h = Harness(str(tmp_path), engines=None)
        try:
            await _admits_beta_beside_dead_alpha(h, str(tmp_path), mark_down_first=True)
        finally:
            await h.close()
    run(main())


def test_without_a_table_a_worker_that_never_saw_the_dead_engine_admits_a_name(tmp_path):
    """Catches the probe reading only this worker's cached rows: another worker registered the engine that is now
    gone, this one has not refreshed, and the registration's own check reads the row UP and answers 409."""
    async def main():
        h = Harness(str(tmp_path), engines=None, registry=Registry(tmp_path / "engines.db"))
        other_worker = Registry(tmp_path / "engines.db")
        beta = os.path.join(str(tmp_path), "beta.1.sock")
        try:
            other_worker.register("alpha", "fake", [], os.path.join(str(tmp_path), "alpha.1.sock"), 1, False, [],
                                  alone=True)   # nothing listens there
            assert h.registry.rows() == []
            async with serve_uds(h.engine, beta):
                r = await h.register("beta", beta)
                assert r.status_code == 200, r.text
        finally:
            other_worker.close()
            await h.close()
    run(main())


@contextlib.asynccontextmanager
async def _worker_that_holds_only_the_down_row(tmp_path):
    """A gateway worker whose copy holds only alpha, DOWN, while another worker has admitted beta, UP and served."""
    h = Harness(str(tmp_path), engines=None, registry=Registry(tmp_path / "engines.db"))
    other_worker = Registry(tmp_path / "engines.db")
    alpha, beta = os.path.join(str(tmp_path), "alpha.1.sock"), os.path.join(str(tmp_path), "beta.1.sock")
    try:
        async with serve_uds(h.engine, alpha):
            assert (await h.register("alpha", alpha)).status_code == 200
        h.registry.mark_refusing_down()
        async with serve_uds(h.engine, beta):
            other_worker.register("beta", "fake", [], beta, 2, False, [], alone=True)
            assert [(e.name, e.up) for e in h.registry.rows()] == [("alpha", False)]   # this worker's copy
            yield h
    finally:
        other_worker.close()
        await h.close()


def test_without_a_table_a_worker_that_holds_only_the_down_row_routes_to_the_engine_up(tmp_path):
    """Catches a worker whose copy holds only the dead engine's DOWN row answering 503 to a create and to a route
    no id names while another worker has admitted an engine that is UP: the refresh a 503 triggers must lead the
    one-engine route to the UP row, not to the DOWN row it read first."""
    async def main():
        async with _worker_that_holds_only_the_down_row(tmp_path) as h:
            r = await h.get("/api/v1/some_new_route")   # first: no earlier request has refreshed the copy
            assert r.status_code == 200 and h.engine.requests[-1]["path"] == "/api/v1/some_new_route", r.text
        (tmp_path / "create").mkdir()
        async with _worker_that_holds_only_the_down_row(tmp_path / "create") as h:
            sid = await h.create_session()
            r = await h.post_json("/api/v1/create_model", _create(sid))
            assert r.status_code == 200 and r.json()["model_id"].startswith("model_beta_"), r.text
    run(main())


def test_without_a_table_an_id_that_names_no_engine_reaches_the_engine_up_from_a_stale_worker(tmp_path):
    """Catches the one-engine route re-reading the registry only when this worker's copy is empty: a copy that
    holds only the DOWN row names it for an id that names no engine, and the request gets a final 404."""
    async def main():
        async with _worker_that_holds_only_the_down_row(tmp_path) as h:
            sid = await h.create_session()
            r = await h.post_json("/api/v1/create_sampling_session", {
                "session_id": sid, "sampling_session_seq_id": 0,
                "model_path": "tinker://model_0123456789abcdef/sampler_weights/x"})
            assert r.status_code == 200, r.text
            assert h.engine.requests[-1]["path"] == "/api/v1/resolve_sampler_target"
    run(main())


def test_without_a_table_a_gateway_started_beside_a_down_row_fills_from_the_engine_up(tmp_path):
    """Catches the start-up fill naming every registered row: an earlier release's model rows with no engine
    are recorded for the DOWN engine it reads first, and requests for them get its 404 while the UP engine
    holds them."""
    async def main():
        loaded = _null_engine_store(tmp_path / "sessions.db")
        registry = Registry()
        registry.register("alpha", "fake", [], os.path.join(str(tmp_path), "alpha.1.sock"), 1, False, [],
                          alone=True)   # nothing listens there
        registry.mark_refusing_down()
        registry.register("beta", "fake", [], os.path.join(str(tmp_path), "beta.1.sock"), 2, False, [], alone=True)
        assert [r.name for r in registry.rows()] == ["alpha", "beta"]   # the DOWN row is read first
        h = Harness(str(tmp_path), engines=None, store=SessionStore(tmp_path / "sessions.db"), registry=registry)
        try:
            assert h.store.engine_of_model(loaded) == "beta"
        finally:
            await h.close()
    run(main())


def test_a_model_whose_engine_unregistered_leaves_the_reap_queue(tmp_path):
    """Catches a model of an engine that stopped cleanly being queued again on every reap, forever."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                session_id = await h.create_session()
                model_id = (await h.post_json("/api/v1/create_model", _create(session_id))).json()["model_id"]
                r = await h.control.delete("/engines/fake", params={"socket": h.engine_socket})
                assert r.status_code == 204, r.text
            assert h.store.claim_expired(-1) == [(f"session {session_id} expired", [model_id])]
            await h.gateway.free_model(model_id, "test")
            assert h.store.claim_expired(-1) == []
            assert not [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"]
        finally:
            await h.close()
    run(main())


def test_a_model_that_names_no_engine_is_still_retried(tmp_path):
    """Catches a reap that drops a model whose engine it cannot name (an earlier-shape id, no record): the
    engine that holds it would never get the delete."""
    async def main():
        h = Harness(str(tmp_path), engines=None)
        try:
            session_id = await h.create_session()
            model_id = "model_0123456789abcdef"
            h.store.add_model(session_id, model_id, 0, "fake/tiny", "fake")
            h.store.settle_model(model_id, True)
            claimed = [(f"session {session_id} expired", [model_id])]
            assert h.store.claim_expired(-1) == claimed
            await h.gateway.free_model(model_id, "test")
            assert h.store.claim_expired(-1) == claimed
        finally:
            await h.close()
    run(main())
