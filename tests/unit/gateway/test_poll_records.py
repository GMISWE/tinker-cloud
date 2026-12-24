"""What an engine tells of its samplers and failed creates in the answer to a poll: the gateway that forwards it records it."""
import asyncio
import json

import orjson
from tinkercloud_state_client import StateRefused, StateUnavailable

from training.gateway import app as gateway_app
from training.utils.helpers import CREATE_FAILED_HEADER, SAMPLER_CREATED_HEADER

from .support import HEX, MODEL, Harness, run, serve_uds

SAMPLER = f"{MODEL}_0_{HEX[:8]}"
CREATED = {"sampler_id": SAMPLER, "model_id": MODEL, "pinned_version": 2, "model_path": f"tinker://{MODEL}/sampler_weights/é",
           "base_model": "fake/tiny"}
POLL = {"request_id": f"req_fake_{HEX}"}
PROMPT = {"prompt": {"tokens": [1, 2, 3]}, "num_samples": 1, "sampling_params": {"max_tokens": 2}}


class Polled:
    """The harness's engine, whose answer to a poll is `status` with `header`, and to a create that the create failed before."""

    def __init__(self, engine) -> None:
        self.engine, self.status, self.header = engine, 200, (SAMPLER_CREATED_HEADER, json.dumps(CREATED))

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope["path"] == "/api/v1/create_model":
            async def named(message):
                if message["type"] == "http.response.start":
                    model_id = dict(scope["headers"])[b"x-model-id"]
                    message = {**message, "headers": [*message["headers"], (CREATE_FAILED_HEADER.encode(), model_id)]}
                await send(message)
            return await self.engine(scope, receive, named)
        if scope["type"] != "http" or not scope["path"].startswith("/api/v1/retrieve_future"):
            return await self.engine(scope, receive, send)
        body = orjson.dumps({"error": "no GPU"} if self.status >= 400 else {"sampling_session_id": SAMPLER})
        await send({"type": "http.response.start", "status": self.status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
            (self.header[0].encode(), self.header[1].encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})


def with_gateway(tmp_path, test) -> None:
    async def main():
        h = Harness(str(tmp_path))
        engine = Polled(h.engine)
        try:
            async with serve_uds(engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                h.store.add_model(sid, MODEL, 0, "fake/tiny", "fake")
                await test(h, engine, sid)
        finally:
            await h.close()
    run(main())


def test_the_gateway_that_forwards_a_save_records_its_sampler_first(tmp_path):
    """Catches a sampler id the SDK holds and no gateway can route, and a header of ours that reaches the SDK."""
    async def test(h, engine, sid):
        for path, body in (("/api/v1/retrieve_future", POLL), (f"/api/v1/retrieve_future/{POLL['request_id']}", {})):
            r = await h.post_json(path, body)
            assert r.status_code == 200 and r.json() == {"sampling_session_id": SAMPLER}
            assert SAMPLER_CREATED_HEADER.lower() not in r.headers
            assert (await h.get(f"/api/v1/sessions/{sid}")).json()["sampler_ids"] == [SAMPLER]
        assert (await h.get(f"/api/v1/samplers/{SAMPLER}")).json()["base_model"] == "fake/tiny"
        await h.post_json("/api/v1/asample", {**PROMPT, "sampling_session_id": SAMPLER})
        assert h.engine.requests[-1]["headers"]["x-pinned-version"] == "2"
    with_gateway(tmp_path, test)


def test_a_second_record_of_a_sampler_changes_nothing(tmp_path):
    """Catches a late answer that moves the sampler behind newer ones, or back to an engine start it no longer follows."""
    async def test(h, engine, sid):
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 200
        first = await h.gateway.store.load_sampler(SAMPLER)
        await h.gateway.store.bind_sampler(first, "/tmp/next.sock")
        h.store.add_sampler("newer", sid, MODEL, "fake/tiny", None, None)
        await h.gateway.store.add_sampler(first)   # as a gateway that has not seen it does
        assert (await h.gateway.store.load_sampler(SAMPLER)).engine_start == "/tmp/next.sock"
        assert (await h.get(f"/api/v1/sessions/{sid}")).json()["sampler_ids"] == [SAMPLER, "newer"]
    with_gateway(tmp_path, test)


def test_a_state_server_that_is_away_costs_a_save_a_wait(tmp_path, monkeypatch):
    """Catches a save that is lost because its sampler could not be recorded at once, and an answer that names a sampler
    nobody recorded."""
    async def test(h, engine, sid):
        real, errors = h.gateway.store.session_of_model, [StateUnavailable("gone"), StateRefused("OOM")]

        async def session_of_model(model_id):
            if errors:
                raise errors.pop(0)
            return await real(model_id)
        monkeypatch.setattr(h.gateway.store, "session_of_model", session_of_model)
        monkeypatch.setattr(gateway_app, "SAMPLER_RECORD_S", 0.2)
        for status in (503, 500):   # it waited long enough: the SDK polls again after either
            r = await h.post_json("/api/v1/retrieve_future", POLL)
            assert r.status_code == status and SAMPLER not in r.text

        async def hangs(model_id):
            await asyncio.sleep(30)
        with monkeypatch.context() as m:   # connected, and no answer: one call may outlast the SDK's own timeout
            m.setattr(h.gateway.store, "session_of_model", hangs)
            assert (await asyncio.wait_for(h.post_json("/api/v1/retrieve_future", POLL), 2)).status_code == 503
        errors += [StateUnavailable("gone")]
        monkeypatch.setattr(gateway_app, "SAMPLER_RECORD_S", 10.0)
        r = await h.post_json("/api/v1/retrieve_future", POLL)
        assert r.status_code == 200 and not errors
        assert (await h.get(f"/api/v1/sessions/{sid}")).json()["sampler_ids"] == [SAMPLER]
    with_gateway(tmp_path, test)


def test_a_sampler_whose_model_or_session_is_gone_ends_the_poll(tmp_path, monkeypatch):
    """Catches a 5xx, which the SDK polls again without a limit, and a sampler row that no session's end removes."""
    async def test(h, engine, sid):
        async def expired(model_id):
            return "session_that_expired"
        with monkeypatch.context() as m:
            m.setattr(h.gateway.store, "session_of_model", expired)
            assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 404
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 200
        with monkeypatch.context() as m:   # this gateway has seen the sampler, and its row went with the session
            m.setattr(h.gateway.store, "session_of_model", expired)
            await h.gateway.store._state.command(b"DEL", f"sampler:{{{SAMPLER}}}".encode())
            assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 404
        h.store.remove_failed(MODEL, "fake")
        r = await h.post_json("/api/v1/retrieve_future", POLL)
        assert r.status_code == 404 and MODEL in r.json()["error"]
        assert await h.gateway.store.load_sampler(SAMPLER) is None
    with_gateway(tmp_path, test)


def test_the_answer_of_a_failed_create_drops_the_models_row(tmp_path, monkeypatch):
    """Catches a row that holds its model_seq_id after the create failed, an engine that drops another engine's model, and a
    create's error that waits for the state server."""
    async def test(h, engine, sid):
        other = "model_other_0123456789abcdef"
        h.store.add_model(sid, other, 1, "fake/tiny", "other")

        async def models():
            return (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"]
        engine.status, engine.header = 400, (CREATE_FAILED_HEADER, other)
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 400
        assert await models() == [MODEL, other]
        real, errors = h.gateway.store.remove_failed, [StateUnavailable("gone")]

        async def remove_failed(*args):
            if errors:
                raise errors.pop()
            return await real(*args)
        monkeypatch.setattr(h.gateway.store, "remove_failed", remove_failed)
        engine.header = (CREATE_FAILED_HEADER, MODEL)
        r = await asyncio.wait_for(h.post_json("/api/v1/retrieve_future", POLL), 0.9)
        assert r.status_code == 400 and r.json() == {"error": "no GPU"} and CREATE_FAILED_HEADER.lower() not in r.headers
        assert await models() == [MODEL, other]
        await asyncio.wait(h.gateway._owed, timeout=5)
        assert await models() == [other]

        async def hangs(*args):
            await asyncio.sleep(1.5)
            return await real(*args)
        h.store.add_model(sid, MODEL, 0, "fake/tiny", "fake")
        with monkeypatch.context() as m:   # connected, and no answer yet
            m.setattr(h.gateway.store, "remove_failed", hangs)
            r = await asyncio.wait_for(h.post_json("/api/v1/retrieve_future", POLL), 0.9)
            assert r.status_code == 400 and await models() == [MODEL, other]
            await asyncio.wait(h.gateway._owed, timeout=5)
        assert await models() == [other]
        monkeypatch.setattr(gateway_app, "FAILED_CREATE_RECORD_S", 0.5)
        errors += [StateUnavailable("gone")] * 9
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 400
        await asyncio.wait(h.gateway._owed, timeout=5)
        assert not h.gateway._owed and errors   # it gave up: hours later the id may be a newer model's
        h.store.add_model(sid, MODEL, 0, "fake/tiny", "fake")
        monkeypatch.setattr(h.gateway.store, "remove_failed", hangs)   # it would drop the row after 1.5 s
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 400
        await asyncio.sleep(1.5)
        assert await models() == [MODEL, other]
    with_gateway(tmp_path, test)


def test_the_answer_to_a_resent_create_that_failed_drops_the_row_again(tmp_path):
    """Catches the row the resend recorded, for a client that does not poll the failed create once more."""
    async def test(h, engine, sid):
        r = await h.post_json("/api/v1/create_model", {"session_id": sid, "model_seq_id": 1, "base_model": "fake/tiny"})
        assert r.status_code == 200 and r.json()["model_id"] != MODEL and CREATE_FAILED_HEADER.lower() not in r.headers, r.text
        assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [MODEL]
    with_gateway(tmp_path, test)


def test_a_gateway_that_stops_names_the_records_it_drops(tmp_path, monkeypatch, caplog):
    """Catches the row of a failed create that stays after a restart of the gateway with no line that says why."""
    async def test(h, engine, sid):
        async def away(*args):
            raise StateUnavailable("gone")
        monkeypatch.setattr(h.gateway.store, "remove_failed", away)
        engine.status, engine.header = 400, (CREATE_FAILED_HEADER, MODEL)
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 400
    with_gateway(tmp_path, test)
    assert f"The gateway stops, and the failed create of {MODEL} is not recorded" in caplog.text


def test_a_late_drop_leaves_the_model_a_new_start_of_the_engine_made(tmp_path, monkeypatch):
    """Catches a failed create's drop, waiting for the state server, that takes the live model a resend made under the same id
    after the engine started again."""
    async def test(h, engine, sid):
        real, errors = h.gateway.store.remove_failed, [StateUnavailable("gone")]

        async def remove_failed(*args):
            if errors:
                raise errors.pop()
            return await real(*args)
        monkeypatch.setattr(h.gateway.store, "remove_failed", remove_failed)
        engine.status, engine.header = 400, (CREATE_FAILED_HEADER, MODEL)
        assert (await h.post_json("/api/v1/retrieve_future", POLL)).status_code == 400
        await h.register(socket=h.engine_socket + ".2", pid=4243)
        await asyncio.wait(h.gateway._owed, timeout=5)
        assert not errors and (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [MODEL]
    with_gateway(tmp_path, test)
