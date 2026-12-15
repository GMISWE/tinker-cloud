"""Two stand-in engines behind one in-process gateway: routing by the engines table, by an id's engine and by the
gateway's record of a create-via-load; DOWN engines' ids answered by the gateway; capabilities and the views
over every engine's records answered by the gateway; and the table without TINKERCLOUD_ENGINES."""
import asyncio
import contextlib
import os
import re
import socket
import sqlite3
import time
from typing import List

import httpx
import orjson
import pytest
import zstandard

from training.config import EngineEntry, EnginesTable, TrainingConfig
from training.gateway import routing
from training.gateway.app import GatewayRefused, control_face, open_shared
from training.gateway.registry import Registry, RegistryConflict, RegistryUnavailable
from training.gateway.sessions import SessionStore
from training.models.responses import CAPABILITIES_VERSION, SERVER_FEATURES

from .support import ONE_ENGINE, VARIANTS, Harness, RecordingEngine, run, serve_uds

TABLE = EnginesTable(entries=[EngineEntry(name="a", backend="fake", base_models=["fake/a"]),
                              EngineEntry(name="b", backend="fake", base_models=["fake/b"])])
HEX = "0123456789abcdef"
MA, MB, RB = f"model_a_{HEX}", f"model_b_{HEX}", f"req_b_{HEX}"
CROSS = [("GET", "/api/v1/training_runs"), ("GET", "/api/v1/checkpoints"),
         ("GET", "/api/v1/billing/usage/checkpoints/current"), ("POST", "/api/v1/cleanup_futures")]
AGNOSTIC = [("POST", "/api/v1/client/config"), ("POST", "/api/v1/client/dynamic_config"),
            ("POST", "/api/v1/telemetry"), ("GET", "/api/v1/healthz"), ("GET", "/api/v1/some_new_route")]


def _create(session_id: str, base_model: str, seq: int = 0) -> dict:
    return {"session_id": session_id, "model_seq_id": seq, "base_model": base_model, "lora_config": {"rank": 2},
            "optimizer_config": {"type": "adamw"}}


def _paths(engine: RecordingEngine) -> list:
    return [q["path"] for q in engine.requests]


class Two:
    """A gateway over TABLE, engines `a` and `b` on their own sockets, both registered."""

    def __init__(self, tmp: str, engines=TABLE, client: str = "aiohttp", **timing) -> None:
        self.h = Harness(tmp, client, engines=engines, **timing)
        self.a, self.b = RecordingEngine(), RecordingEngine()
        self.sock = {"a": os.path.join(tmp, "a.1.sock"), "b": os.path.join(tmp, "b.1.sock")}

    @contextlib.asynccontextmanager
    async def serving(self, models=None):
        """`models`: name -> the base models the engine declares."""
        models = models or {}
        try:
            async with serve_uds(self.a, self.sock["a"]), serve_uds(self.b, self.sock["b"]):
                for name in ("a", "b"):
                    r = await self.h.register(name, self.sock[name], supported_models=models.get(name))
                    assert r.status_code == 200, r.text
                yield self.h
        finally:
            await self.h.close()

    def down(self, name: str) -> None:
        """What the gateway records when `name`'s socket refuses a fresh connect."""
        row = self.h.registry.get(name)
        assert row is not None
        self.h.registry.mark_down(row)


def test_a_create_goes_to_the_engine_its_base_model_names_and_an_unlisted_one_is_400(tmp_path):
    """Catches routing a create by anything but the table (the first engine took every create), and a base
    model no entry lists reaching an engine."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            ra = await h.post_json("/api/v1/create_model", _create(sid, "fake/a", 0))
            rb = await h.post_json("/api/v1/create_model", _create(sid, "fake/b", 1))
            assert ra.json()["model_id"].startswith("model_a_") and rb.json()["model_id"].startswith("model_b_")
            assert _paths(t.a) == ["/api/v1/create_model"] and _paths(t.b) == ["/api/v1/create_model"]
            r = await h.post_json("/api/v1/create_model", _create(sid, "fake/c", 2))
            assert r.status_code == 400 and "'fake/c'" in r.json()["error"], r.text
            assert len(t.a.requests) == 1 and len(t.b.requests) == 1
    run(main())


def test_create_conflict_is_reported_even_when_the_other_base_model_engine_is_down(tmp_path):
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            path = "/api/v1/create_model"
            first = await h.post_json(path, _create(sid, "fake/a"))
            assert first.status_code == 200, first.text
            t.down("b")
            conflict = await h.post_json(path, _create(sid, "fake/b"))
            assert conflict.status_code == 409 and "model_seq_id 0" in conflict.json()["error"], conflict.text
            assert (await h.post_json(path, _create(sid, "fake/b", 1))).status_code == 503
            assert t.b.requests == []
    run(main())


def test_without_a_table_one_engine_of_any_name_serves_every_base_model_and_a_second_name_is_409(tmp_path):
    """Catches the unset table tied to the backend's name (an engine named otherwise left running unregistered),
    and a second engine admitted beside the first."""
    async def main():
        h = Harness(str(tmp_path), engines=None)
        sock = os.path.join(str(tmp_path), "zed.1.sock")
        try:
            async with serve_uds(h.engine, sock):
                assert (await h.register("zed", sock)).status_code == 200
                r = await h.register("other", os.path.join(str(tmp_path), "other.1.sock"))
                assert r.status_code == 409 and "'zed'" in r.json()["error"] and "'other'" in r.json()["error"], r.text
                assert [e.name for e in h.registry.rows()] == ["zed"]
                sid = await h.create_session()
                r = await h.post_json("/api/v1/create_model", _create(sid, "any/model"))
                assert r.status_code == 200 and r.json()["model_id"].startswith("model_zed_"), r.text
                assert (await h.register("zed", os.path.join(str(tmp_path), "zed.2.sock"), pid=5)).status_code == 200
        finally:
            await h.close()
    run(main())


def test_a_down_engines_ids_are_404_and_its_socket_receives_nothing(tmp_path):
    """Catches a request for a DOWN engine's model forwarded (a 503 the SDK retries for hours) or answered
    without naming the id, on every route that carries an id."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            h.store.add_model(sid, MB, 0, "fake/b", "b")
            sampler = h.store.add_sampler("smp-1", sid, MB, "fake/b", None, None)
            h.gateway.samplers.put(sampler)
            t.down("b")
            sent = []
            for path in sorted(routing.BODY_ID_OPS):
                sent.append(("POST", path, {"model_id": MB, "request_id": RB}))
            for path in ("/api/v1/asample", "/api/v1/sample", "/api/v1/create_sampling_client"):
                sent.append(("POST", path, {"sampling_session_id": "smp-1"}))
            sent.append(("POST", "/api/v1/retrieve_futures", {"target": {"sampling_session_id": "smp-1"}}))
            sent += [("POST", f"/api/v1/retrieve_future/{RB}", {"request_id": RB}),
                     ("GET", f"/api/v1/training_runs/{MB}", None), ("GET", f"/api/v1/training_runs/{MB}/checkpoints", None),
                     ("GET", f"/api/v1/external_weights/{MB}/n/adapter_config.json", None),
                     ("GET", f"/api/v1/get_tokenizer?model_id={MB}", None)]
            for method, path, doc in sent:
                if method == "GET":
                    r = await h.get(path)
                else:
                    r = await h.post_json(path, doc)
                assert r.status_code == 404, (path, r.text)
                assert MB in r.json()["error"] or RB in r.json()["error"], (path, r.text)
            assert t.b.requests == []
            # an UP engine's unknown id is forwarded, and its 404 relayed
            t.a.answers["/api/v1/forward_backward"] = 404
            r = await h.post_json("/api/v1/forward_backward", {"model_id": MA})
            assert r.status_code == 404 and r.json()["error"] == "engine says 404", r.text
            assert _paths(t.a) == ["/api/v1/forward_backward"]
    run(main())


def test_a_down_engines_model_is_reaped_without_a_delete_and_counts_no_checkpoints(tmp_path):
    """Catches a reap that retries a delete to a dead engine forever, and a session search that fails the whole
    page with 503 for one run on a DOWN engine."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            h.store.add_model(sid, MB, 0, "fake/b", "b")
            t.down("b")
            r = await h.post_json("/api/v1/sessions/search", {"session_id": sid})
            assert r.status_code == 200 and r.json()["sessions"][0]["checkpoints_count"] == 0, r.text
            assert _paths(t.b) == []
            await h.gateway.free_model(MB, "test")
            assert t.b.requests == [] and MB not in h.store.model_ids()
            assert h.store.claim_expired(-1) == []
    run(main())


def test_capabilities_are_the_gateways_from_the_registrations_filtered_by_the_table(tmp_path):
    """Catches capabilities forwarded to one engine (the other's models missing), a model listed by an engine the
    table does not give it, and a DOWN engine's models dropped (their creates answer 503 and are retried)."""
    async def main():
        empty = Harness(str(tmp_path / "none"), engines=TABLE)
        try:
            assert (await empty.get("/api/v1/get_server_capabilities")).status_code == 503
        finally:
            await empty.close()
        t = Two(str(tmp_path))
        async with t.serving({"a": ["fake/a", "fake/b"], "b": ["fake/b", "fake/x"]}) as h:
            for state in ("both up", "b down"):
                r = await h.get("/api/v1/get_server_capabilities")
                assert r.status_code == 200, (state, r.text)
                doc = r.json()
                assert sorted(m["model_name"] for m in doc["supported_models"]) == ["fake/a", "fake/b"], (state, doc)
                assert doc["features"] == SERVER_FEATURES and doc["version"] == CAPABILITIES_VERSION
                t.down("b")
            assert t.a.requests == [] and t.b.requests == []
    run(main())


def test_the_views_over_every_engines_records_are_501_with_a_table_of_two_and_forwarded_with_one(tmp_path):
    """Catches a list answered by one engine alone: the SDK cannot tell it is missing the other's records. With
    b DOWN, and with b not registered at all (a start, or a stop), a's answer would still miss b's."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            for state in ("both up", "b down", "b not registered"):
                if state == "b not registered":
                    assert (await h.control.delete("/engines/b", params={"socket": t.sock["b"]})).status_code == 204
                for method, path in CROSS:
                    r = await (h.get(path) if method == "GET" else h.post_json(path, {}))
                    assert r.status_code == 501 and "two or more engines" in r.json()["error"], (state, path, r.text)
                if state == "both up":
                    t.down("b")
            assert t.a.requests == [] and t.b.requests == []
        for engines in (ONE_ENGINE, None):
            (tmp_path / f"one-{engines is None}").mkdir()
            h = Harness(str(tmp_path / f"one-{engines is None}"), engines=engines)
            try:
                async with serve_uds(h.engine, h.engine_socket):
                    assert (await h.register()).status_code == 200
                    for method, path in CROSS:
                        r = await (h.get(path) if method == "GET" else h.post_json(path, {}))
                        assert r.status_code == 200, (engines, path, r.text)
                    assert [q["path"] for q in h.engine.requests] == [p for _, p in CROSS]
            finally:
                await h.close()
    run(main())


def test_a_route_no_engine_owns_goes_to_the_first_up_engine_by_name(tmp_path):
    """Catches such a route sent to a DOWN engine (a 503 for a call any engine answers), or to none."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            for method, path in AGNOSTIC:
                r = await (h.get(path) if method == "GET" else h.post_json(path, {}))
                assert r.status_code == 200, (path, r.text)
            assert _paths(t.a) == [p for _, p in AGNOSTIC] and t.b.requests == []
            t.down("a")
            for method, path in AGNOSTIC:
                r = await (h.get(path) if method == "GET" else h.post_json(path, {}))
                assert r.status_code == 200, (path, r.text)
            assert _paths(t.b) == [p for _, p in AGNOSTIC]
            t.down("b")
            r = await h.post_json("/api/v1/client/config", {})
            assert r.status_code == 503, r.text
    run(main())


@pytest.mark.parametrize("client", VARIANTS)
def test_a_route_no_engine_owns_goes_past_an_engine_that_refuses_the_connect(tmp_path, client):
    """Catches such a route answered 503 while `b` is UP, when this worker's row for `a`, first by name, still
    says UP after `a` died (kill -9 leaves its socket file, refusing); the POSTs' streamed bodies must reach `b`
    whole. Then, with `b` dead too, a resend that does not end."""
    async def main():
        t = Two(str(tmp_path), client=client)
        dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        dead.bind(t.sock["a"])
        dead.close()   # the file stays and nothing listens on it
        try:
            async with serve_uds(t.b, t.sock["b"]):
                for name in ("a", "b"):
                    assert (await t.h.register(name, t.sock[name])).status_code == 200
                assert t.h.registry.get("a").up
                for method, path in AGNOSTIC:
                    r = await (t.h.get(path) if method == "GET" else t.h.post_json(path, {}))
                    assert r.status_code == 200, (path, r.text)
                assert _paths(t.b) == [p for _, p in AGNOSTIC] and t.a.requests == []
                assert [q["body"] for q in t.b.requests if q["method"] == "POST"] == [b"{}"] * 3
                assert not t.h.registry.get("a").up
            # `b` has stopped serving and its row still says UP
            assert t.h.registry.get("b").up
            r = await asyncio.wait_for(t.h.post_json("/api/v1/client/config", {}), 10)   # an endless resend fails here
            assert r.status_code == 503 and r.json()["error"].startswith("engine b unreachable"), r.text
            assert not t.h.registry.get("b").up
        finally:
            await t.h.close()
    run(main())


def test_a_create_via_load_id_routes_by_the_gateways_record(tmp_path):
    """Catches a create-via-load id (it names no engine) sent to the first engine by name instead of the one
    that holds it, an unrecorded one sent anywhere, its reap's delete sent elsewhere, and a load whose base
    model the table gives another engine than its checkpoint's."""
    async def main():
        t = Two(str(tmp_path), session_timeout_s=0.2, session_reap_interval_s=0.05)
        async with t.serving() as h:
            sid = await h.create_session()
            r = await h.post_json("/api/v1/load_weights", {"session_id": sid, "model_seq_id": 0,
                                                           "path": f"tinker://{MB}/weights/w"})
            assert r.status_code == 200, r.text
            loaded = f"{sid}:train:0"
            assert h.store.engine_of_model(loaded) == "b" and _paths(t.b) == ["/api/v1/load_weights"]
            r = await h.post_json("/api/v1/forward_backward", {"model_id": loaded})
            assert r.status_code == 200 and _paths(t.b)[-1] == "/api/v1/forward_backward" and t.a.requests == []
            r = await h.post_json("/api/v1/forward_backward", {"model_id": f"{sid}:train:9"})
            assert r.status_code == 404 and f"{sid}:train:9" in r.json()["error"], r.text
            assert len(t.b.requests) == 2 and t.a.requests == []
            r = await h.post_json("/api/v1/load_weights", {"session_id": sid, "model_seq_id": 1, "base_model": "fake/a",
                                                           "path": f"tinker://{MB}/weights/w"})
            assert r.status_code == 400 and "'a'" in r.json()["error"] and "'b'" in r.json()["error"], r.text
            assert len(t.b.requests) == 2 and h.store.engine_of_model(f"{sid}:train:1") is None
            deleted = []
            t.b.on_request = lambda q: deleted.append(orjson.loads(q["body"])["model_id"]) \
                if q["path"] == "/api/v1/delete_model" else None
            await h.gateway.start()
            for _ in range(40):
                if deleted:
                    break
                await asyncio.sleep(0.05)
            assert deleted == [loaded] and "/api/v1/delete_model" not in _paths(t.a)
    run(main())


def _null_engine_store(path) -> str:
    """A store an earlier release wrote: a create-via-load model recorded with no engine. Returns its id."""
    store = SessionStore(path)
    sid = store.create_session([], {}, "t", None)
    store.add_model(sid, f"{sid}:train:0", 0, "fake/tiny", "fake")
    store.settle_model(f"{sid}:train:0", True)
    store.close()
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE session_models SET engine = NULL")
        conn.commit()
    return f"{sid}:train:0"


def test_a_model_recorded_without_an_engine_goes_to_the_one_engine(tmp_path):
    """Catches such a model answered 404 (no record) after the upgrade, though its engine still holds it."""
    async def main():
        loaded = _null_engine_store(tmp_path / "sessions.db")
        h = Harness(str(tmp_path), store=SessionStore(tmp_path / "sessions.db"))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                assert h.store.engine_of_model(loaded) == "fake" and h.store.unassigned_models() == []
                r = await h.post_json("/api/v1/forward_backward", {"model_id": loaded})
                assert r.status_code == 200 and h.engine.requests[-1]["path"] == "/api/v1/forward_backward", r.text
        finally:
            await h.close()
    run(main())


def test_a_gateway_restarted_beside_a_registered_engine_fills_the_rows_without_an_engine(tmp_path):
    """Catches the fill run only on a registration: a gateway upgraded while its engine stays registered (and
    heartbeats, never registering again) answers 404 for that engine's live model."""
    async def main():
        loaded = _null_engine_store(tmp_path / "sessions.db")
        registry = Registry()
        h0 = Harness(str(tmp_path))   # only for its engine_socket path
        await h0.close()
        registry.register("fake", "fake", [], h0.engine_socket, 4242, False, [])
        h = Harness(str(tmp_path), store=SessionStore(tmp_path / "sessions.db"), registry=registry)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                assert h.store.engine_of_model(loaded) == "fake"
                r = await h.post_json("/api/v1/forward_backward", {"model_id": loaded})
                assert r.status_code == 200 and h.engine.requests[-1]["path"] == "/api/v1/forward_backward", r.text
        finally:
            await h.close()
    run(main())


def test_a_reap_reads_the_registry_again_before_it_takes_a_down_row_as_the_model_gone(tmp_path):
    """Catches a worker whose cached row is DOWN confirming a reap without a delete, while another worker has
    taken the engine's new registration: the model would stay on the engine, holding its memory."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            h.store.add_model(sid, MB, 0, "fake/b", "b")
            t.down("b")
            # another worker's registration of b, which this worker's cache has not read yet
            h.registry._conn.execute("UPDATE engines SET down_at = NULL, pid = 9999, registered_at = ? "
                                     "WHERE name = 'b'", (time.time(),))
            assert not h.registry.get("b").up
            await h.gateway.free_model(MB, "test")
            assert _paths(t.b) == ["/api/v1/delete_model"], _paths(t.b)
    run(main())


def test_two_engines_refuse_to_start_over_an_earlier_releases_files(tmp_path):
    """Catches a gateway of several engines serving while a model has no engine to route to, or while an
    earlier release's records sit where no engine reads them (a checkpoint answers "not found")."""
    cfg = TrainingConfig.from_env({"storage": {"metadata_dir": tmp_path}, "engines": TABLE}, environ={})
    _null_engine_store(tmp_path / "sessions.db")
    with pytest.raises(GatewayRefused, match=re.escape("1 model(s)")):
        open_shared(cfg)
    with contextlib.closing(sqlite3.connect(tmp_path / "sessions.db")) as conn:
        conn.execute("UPDATE session_models SET engine = 'a'")
        conn.commit()
    (tmp_path / "training_runs").mkdir()
    with pytest.raises(GatewayRefused, match=re.escape(str(tmp_path / "training_runs"))):
        open_shared(cfg)
    (tmp_path / "training_runs").rmdir()
    registry, store = open_shared(cfg)
    store.close()
    registry.close()


def test_down_only_on_a_refused_connect_or_a_gone_socket_and_only_that_registration(tmp_path):
    """Catches DOWN judged from a missed heartbeat (a busy engine's models would answer 404, which the SDK never
    retries), DOWN missed for a socket file that is gone or refuses, and an engine closing a connection before
    it answers read as DOWN or the request sent again."""
    async def main():
        t = Two(str(tmp_path), engines=TABLE)
        h = t.h
        try:
            async with serve_uds(t.a, t.sock["a"]):
                assert (await h.register("a", t.sock["a"])).status_code == 200
                # b's socket file was never made: gone
                assert (await h.register("b", os.path.join(str(tmp_path), "b.gone.sock"))).status_code == 200
                r = await h.post_json("/api/v1/forward_backward", {"model_id": MB})
                assert r.status_code == 404 and MB in r.json()["error"], r.text
                assert not h.registry.get("b").up and h.registry.get("a").up
                # b again, on a file nothing listens on: refused
                refusing = os.path.join(str(tmp_path), "b.refuses.sock")
                bound = socket.socket(socket.AF_UNIX)
                bound.bind(refusing)
                try:
                    assert (await h.register("b", refusing, pid=5)).status_code == 200
                    assert h.registry.get("b").up   # a new registration starts UP
                    r = await h.post_json("/api/v1/forward_backward", {"model_id": MB})
                    assert r.status_code == 404, r.text
                    assert not h.registry.get("b").up
                finally:
                    bound.close()
                # heartbeats stopped: still UP, still served
                await asyncio.sleep(1.0)   # no heartbeat for ten intervals of an engine beating every 0.1 s
                assert h.registry.get("a").up and h.registry.get("a").as_dict(time.time())["heartbeat_age_s"] >= 1.0
                r = await h.post_json("/api/v1/forward_backward", {"model_id": MA})
                assert r.status_code == 200, r.text
                assert (await h.get("/health")).json()["engines"][0] == {"name": "a", "state": "UP"}
        finally:
            await h.close()
    run(main())


def test_health_lists_every_engine_and_answers_within_two_seconds_with_two_hung(tmp_path):
    """Catches engines asked one after another (two hung engines: 3 s), an UP engine whose socket refuses
    listed UP, and a DOWN engine's or a keyless caller's model list."""
    async def main():
        table = EnginesTable(entries=[EngineEntry(name=n, backend="fake", base_models=[f"fake/{n}"]) for n in "abcd"])
        h = Harness(str(tmp_path), engines=table)
        hung = []

        async def never(reader, writer):
            hung.append(writer)
            await asyncio.Event().wait()

        socks = {n: os.path.join(str(tmp_path), f"{n}.1.sock") for n in "abcd"}
        servers = [await asyncio.start_unix_server(never, path=socks[n]) for n in "cd"]
        live = RecordingEngine()
        live.model_ids = [MA]
        try:
            async with serve_uds(live, socks["a"]):
                for n in "abcd":   # b's socket file does not exist
                    assert (await h.register(n, socks[n])).status_code == 200
                t0 = time.monotonic()
                r = await h.get("/health")
                took = time.monotonic() - t0
                assert r.status_code == 200 and took < 2.0, (r.text, took)
                engines = {e["name"]: e for e in r.json()["engines"]}
                assert [engines[n]["state"] for n in "abcd"] == ["UP", "DOWN", "UP", "UP"], engines
                assert "error" not in engines["a"] and all("engine " + n in engines[n]["error"] for n in "cd"), engines
                assert r.json()["model_ids"] == [MA], r.text
                assert (await h.get("/health", key="")).json()["model_ids"] is None
        finally:
            for w in hung:
                w.close()
            for s in servers:
                s.close()
                await s.wait_closed()
            await h.close()
    run(main())


def test_a_zstd_proto_body_and_a_create_via_load_id_route_to_their_own_engine(tmp_path):
    """Catches a compressed forward_backward sent to the first engine by name (its body was not opened), and a
    create-via-load model_id overridden by a later field that names another engine's checkpoint."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            raw = b"\x0a" + bytes([len(MB)]) + MB.encode() + b"\x12\x04abcd" * 1000   # field 1, then the rest
            r = await h.post("/api/v1/forward_backward", zstandard.ZstdCompressor().compress(raw),
                             **{"content-type": "application/x-protobuf", "content-encoding": "zstd"})
            assert r.status_code == 200, r.text
            assert _paths(t.b) == ["/api/v1/forward_backward"] and t.a.requests == []
            sid = await h.create_session()
            h.store.add_model(sid, f"{sid}:train:0", 0, "fake/b", "b")
            r = await h.post_json("/api/v1/load_weights", {"model_id": f"{sid}:train:0", "seq_id": 1,
                                                           "path": f"tinker://{MA}/weights/w"})
            assert r.status_code == 200 and _paths(t.b)[-1] == "/api/v1/load_weights" and t.a.requests == [], r.text
    run(main())


def test_without_a_table_two_workers_cannot_each_admit_a_name(tmp_path):
    """Catches the one-engine check read before the write: a worker that has not yet seen another's
    registration admits a second name."""
    a, b = Registry(tmp_path / "engines.db"), Registry(tmp_path / "engines.db")
    a.register("x", "fake", None, "/tmp/x.sock", 1, False, [], alone=True)
    with pytest.raises(RegistryConflict, match="'x'"):
        b.register("y", "fake", None, "/tmp/y.sock", 2, False, [], alone=True)   # b never refreshed
    assert b.register("x", "fake", None, "/tmp/x.2.sock", 3, False, [], alone=True).pid == 3


def test_an_engine_whose_health_body_is_no_health_is_listed_with_an_error(tmp_path):
    """Catches the gateway's /health turned into a 500 by one engine's body."""
    async def main():
        h = Harness(str(tmp_path))

        async def garbled(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 3\r\n\r\nnot")
            await writer.drain()
            writer.close()

        server = await asyncio.start_unix_server(garbled, path=h.engine_socket)
        try:
            await h.register()
            r = await h.get("/health")
            assert r.status_code == 200, r.text
            [entry] = r.json()["engines"]
            assert entry["state"] == "UP" and "engine fake" in entry["error"], r.text
        finally:
            server.close()
            await server.wait_closed()
            await h.close()
    run(main())


_ROW = {"name": "fake", "backend": "fake", "gpus": [0, 1], "socket": "/tmp/fake.sock", "pid": 7,
        "base_model_sampling": False, "supported_models": []}


def test_down_belongs_to_the_registration_whose_socket_refused_and_reaches_other_workers(tmp_path):
    """Catches a late refusal on an earlier start's socket marking the newer registration DOWN (its models would
    answer 404), a registration that does not clear DOWN, and DOWN kept in one worker's cache only."""
    registry = Registry()
    first = registry.register(**_ROW)
    registry.register(**{**_ROW, "socket": "/tmp/fake.2.sock", "pid": 8})
    registry.mark_down(first)   # a late refusal on the earlier start's socket
    assert registry.get("fake").up and registry.first_up().pid == 8
    registry.mark_down(registry.get("fake"))
    assert not registry.get("fake").up and registry.first_up() is None
    assert registry.get("fake").as_dict(time.time())["state"] == "DOWN"
    assert registry.register(**{**_ROW, "socket": "/tmp/fake.3.sock", "pid": 9}).up
    a, b = Registry(tmp_path / "engines.db"), Registry(tmp_path / "engines.db")
    a.register(**_ROW)
    b.refresh()
    a.mark_down(a.get("fake"))
    b.refresh()
    assert not b.get("fake").up


def test_a_registration_whose_backend_is_not_the_tables_is_409():
    """Catches an engine of another backend serving the base models the table gives to this name."""
    async def main():
        registry = Registry()
        app = control_face(registry, TABLE)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as c:
            r = await c.post("/engines/register", json={**_ROW, "name": "a", "backend": "automodel"})
            assert r.status_code == 409 and "the table gives it 'fake'" in r.json()["error"], r.text
            assert registry.rows() == []
    run(main())


def test_a_dropped_create_via_load_models_checkpoints_still_route_to_its_engine(tmp_path):
    """Catches the engine of a create-via-load id forgotten when its model is reaped: its checkpoints, named
    tinker://<that id>/..., stay on the engine, and a load of one would answer 404 though it exists."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            loaded = f"{sid}:train:0"
            h.store.add_model(sid, loaded, 0, "fake/b", "b")
            h.store.remove_model(loaded)
            assert h.store.model_ids() == []
            r = await h.post_json("/api/v1/weights_info", {"tinker_path": f"tinker://{loaded}/weights/w"})
            assert r.status_code == 200 and _paths(t.b) == ["/api/v1/weights_info"] and t.a.requests == [], r.text
    run(main())


def test_a_registration_marked_down_twice_is_logged_once(caplog):
    """Catches a DOWN warning for every failing request to one dead engine, and one for an earlier start."""
    registry = Registry()
    first = registry.register(**_ROW)
    registry.register(**{**_ROW, "socket": "/tmp/fake.2.sock", "pid": 8})
    with caplog.at_level("WARNING", logger="training.gateway.registry"):
        registry.mark_down(first)   # an earlier start's socket: the registration is the newer one
        registry.mark_down(registry.get("fake"))
        registry.mark_down(registry.get("fake"))
    assert [r.getMessage() for r in caplog.records if "marked DOWN" in r.getMessage()] == [
        "Engine fake marked DOWN: its socket /tmp/fake.2.sock refuses connections"]


def test_a_trailing_slash_routes_as_the_path_without_it(tmp_path):
    """Catches `/x/` missing every exact-path decision: a cross-engine list answered by one engine, and a
    forward_backward sent to the first engine by name instead of its model's."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            for method, path in CROSS:
                r = await (h.get(path + "/") if method == "GET" else h.post_json(path + "/", {}))
                assert r.status_code == 501 and "two or more engines" in r.json()["error"], (path, r.text)
            r = await h.post_json("/api/v1/forward_backward/", {"model_id": MB})
            assert r.status_code == 200 and _paths(t.b) == ["/api/v1/forward_backward"] and t.a.requests == [], r.text
    run(main())


def test_a_stopped_engines_runs_count_no_checkpoints_and_a_busy_registry_is_503(tmp_path):
    """Catches a session search failed with 503 for a whole page because one engine stopped cleanly, and the
    gateway's own routes answering 500 (not a retryable 503) while engines.db is busy."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            sid = await h.create_session()
            h.store.add_model(sid, MB, 0, "fake/b", "b")
            assert (await h.control.delete("/engines/b", params={"socket": t.sock["b"]})).status_code == 204
            r = await h.post_json("/api/v1/sessions/search", {"session_id": sid})
            assert r.status_code == 200 and r.json()["sessions"][0]["checkpoints_count"] == 0, r.text

            def busy():
                raise RegistryUnavailable("database is locked")
            h.registry.refresh = busy
            r = await h.get("/api/v1/get_server_capabilities")
            assert r.status_code == 503 and "engine registry busy" in r.json()["error"], r.text
    run(main())


def test_an_unrecorded_create_via_load_id_goes_to_the_one_engine(tmp_path):
    """Catches a one-engine upgrade answering 404 for the checkpoints of a model an earlier release reaped (no
    record names its engine; before the upgrade they went to the only engine), and a 404 (final for the SDK)
    in place of 503 while that engine has not registered yet."""
    async def main():
        path = {"tinker_path": "tinker://s0:train:3/weights/w"}
        for engines in (ONE_ENGINE, None):
            (tmp_path / f"one-{engines is None}").mkdir()
            h = Harness(str(tmp_path / f"one-{engines is None}"), engines=engines)
            try:
                r = await h.post_json("/api/v1/weights_info", path)
                assert r.status_code == 503 and r.json()["error"] == "no engine registered", (engines, r.text)
                async with serve_uds(h.engine, h.engine_socket):
                    assert (await h.register()).status_code == 200
                    r = await h.post_json("/api/v1/weights_info", path)
                    assert r.status_code == 200 and h.engine.requests[-1]["path"] == "/api/v1/weights_info", r.text
            finally:
                await h.close()
        t = Two(str(tmp_path / "two"))
        (tmp_path / "two").mkdir()
        async with t.serving() as h:
            r = await h.post_json("/api/v1/weights_info", path)
            assert r.status_code == 404 and "s0:train:3" in r.json()["error"], r.text
            assert t.a.requests == [] and t.b.requests == []
    run(main())


def test_an_id_of_an_earlier_shape_goes_to_the_one_engine(tmp_path):
    """Catches a one-engine gateway answering 503 "no engine registered", with its engine UP, for a checkpoint
    whose id names no engine (an earlier release's `model_<hex>`)."""
    async def main():
        path = "tinker://model_0123456789abcdef/sampler_weights/x"
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                sid = await h.create_session()
                r = await h.post_json("/api/v1/create_sampling_session",
                                      {"session_id": sid, "sampling_session_seq_id": 0, "model_path": path})
                assert r.status_code == 200, r.text
                assert [q["path"] for q in h.engine.requests] == ["/api/v1/resolve_sampler_target"]   # its checkpoint, asked of the engine
        finally:
            await h.close()
    run(main())


def test_a_reap_whose_engine_lookup_meets_a_busy_registry_does_not_raise(tmp_path):
    """Catches the reap's engine lookup raising on a busy engines.db: the reaper's free must never raise."""
    async def main():
        h = Harness(str(tmp_path), engines=None)

        def busy():
            raise RegistryUnavailable("database is locked")
        h.registry.refresh = busy
        try:
            await h.gateway.free_model("s9:train:0", "test")   # no row cached: the lookup re-reads, and fails
        finally:
            await h.close()
    run(main())


def test_a_percent_encoded_path_routes_as_the_engine_decodes_it(tmp_path):
    """Catches a decision taken on the path as spelled while the engine routes on it decoded: `training%5Fruns`
    and `checkpoints%2F` reached the first engine with one engine's records, and an id spelled with `%5F` went
    to the first engine instead of its own."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            for method, path in CROSS:
                for spelled in (path.replace("_", "%5F"), path + "%2F"):
                    r = await (h.get(spelled) if method == "GET" else h.post_json(spelled, {}))
                    assert r.status_code == 501 and "two or more engines" in r.json()["error"], (spelled, r.text)
            assert t.a.requests == [] and t.b.requests == []
            r = await h.get("/api/v1/training_runs/" + MB.replace("_", "%5F"))
            assert r.status_code == 200 and _paths(t.b) == [f"/api/v1/training_runs/{MB}"] and t.a.requests == [], r.text
    run(main())


def _registered_elsewhere(h, name: str) -> None:
    """What another worker's registration of `name` writes to engines.db, unseen by this worker's copy."""
    h.registry._conn.execute("UPDATE engines SET down_at = NULL, pid = 9999, registered_at = ? WHERE name = ?",
                             (time.time(), name))


def test_a_base_model_route_and_the_search_read_the_registry_again_for_a_down_copy(tmp_path):
    """Catches a base-model sampling session answered 503 "not up", and a run's checkpoints counted 0 unasked,
    by a worker whose copy still has the engine DOWN after another worker took its new registration."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving({"a": ["fake/a"], "b": ["fake/b"]}) as h:
            sid = await h.create_session()
            t.down("a")
            _registered_elsewhere(h, "a")
            r = await h.post_json("/api/v1/create_sampling_session",
                                  {"session_id": sid, "sampling_session_seq_id": 0, "base_model": "fake/a"})
            assert r.status_code == 400 and "base-model sampling" in r.json()["error"], r.text   # a is UP: its own verdict
            h.store.add_model(sid, MB, 0, "fake/b", "b")
            t.b.answers[f"/api/v1/training_runs/{MB}/checkpoints"] = 404
            t.down("b")
            _registered_elsewhere(h, "b")
            r = await h.post_json("/api/v1/sessions/search", {"session_id": sid})
            assert r.status_code == 200 and f"/api/v1/training_runs/{MB}/checkpoints" in _paths(t.b), r.text
    run(main())


def test_a_registration_on_other_gpus_than_the_tables_is_409():
    """Catches the table's disjoint GPUs promised but never held: an engine started on another's GPUs admitted."""
    async def main():
        table = EnginesTable(entries=[EngineEntry(name="a", backend="fake", gpus=[0, 1], base_models=["fake/a"]),
                                      EngineEntry(name="b", backend="fake", gpus=[2, 3], base_models=["fake/b"])])
        registry = Registry()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=control_face(registry, table)),
                                     base_url="http://gateway") as c:
            r = await c.post("/engines/register", json={**_ROW, "name": "b", "gpus": [0, 1]})
            assert r.status_code == 409 and "the table gives it [2, 3]" in r.json()["error"], r.text
            assert (await c.post("/engines/register", json={**_ROW, "name": "b", "gpus": [3, 2]})).status_code == 200
    run(main())


def _spellings(path: str) -> List[str]:
    """Spellings of `path` the engine's Starlette routes as `path`: a trailing slash (redirected), an encoded
    one, and the last segment percent-encoded whole."""
    head, _, last = path.rpartition("/")
    return [path + "/", path + "%2F", head + "/" + "".join(f"%{ord(c):02X}" for c in last)]


def test_every_spelling_of_a_routed_path_routes_as_the_path(tmp_path):
    """Catches a gateway decision taken on a path as spelled while the engine matches it decoded and without a
    trailing slash: each id-carrying route then reaches the first engine by name, and a cross-engine list one
    engine's records. One case per route of each set the gateway matches by exact path."""
    async def main():
        t = Two(str(tmp_path))
        async with t.serving() as h:
            for path in sorted(routing.BODY_ID_OPS):
                for spelled in _spellings(path):
                    t.a.requests.clear()
                    t.b.requests.clear()
                    r = await h.post_json(spelled, {"model_id": MB})
                    assert r.status_code == 200 and _paths(t.b) == [path] and t.a.requests == [], (spelled, r.text)
            for spelled in _spellings(f"/api/v1/training_runs/{MB}"):
                t.b.requests.clear()
                r = await h.get(spelled)
                assert r.status_code == 200 and _paths(t.b) == [f"/api/v1/training_runs/{MB}"], (spelled, r.text)
            for method, path in CROSS:
                for spelled in _spellings(path):
                    r = await (h.get(spelled) if method == "GET" else h.post_json(spelled, {}))
                    assert r.status_code == 501, (spelled, r.text)
            assert t.a.requests == []
    run(main())
