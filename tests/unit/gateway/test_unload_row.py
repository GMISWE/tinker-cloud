"""unload_model's 200 means the unload was accepted, not that the model is gone: the row stays until the poll of
that future names the model, or until the engine answers that it does not hold it."""
import asyncio

import orjson
from tinkercloud_state_client import StateUnavailable

from training.utils.helpers import MODEL_UNLOADED_HEADER

from .support import Harness, run, serve_uds


def _create(session_id: str) -> dict:
    return {"session_id": session_id, "model_seq_id": 0, "base_model": "fake/tiny",
            "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}}


class UnloadEngine:
    """The harness engine: unload_model answers 200 with a request id; a poll of that id answers the unload result
    and, when `named` is set, the header the gateway drops the row on."""

    def __init__(self, engine, named: bool) -> None:
        self.engine, self.named = engine, named
        self.request_id = "req_fake_unloadrow0001"
        self.model_id = ""

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.engine(scope, receive, send)
        path = scope["path"]
        if path == "/api/v1/unload_model":
            body = b""
            while True:
                m = await receive()
                body += m.get("body", b"")
                if not m.get("more_body", False):
                    break
            model_id = orjson.loads(body)["model_id"]
            self.model_id = model_id
            payload = orjson.dumps({"request_id": self.request_id, "model_id": model_id})
            await send({"type": "http.response.start", "status": 200, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]})
            await send({"type": "http.response.body", "body": payload})
            return
        if path.startswith("/api/v1/retrieve_future"):
            payload = orjson.dumps({"model_id": self.model_id, "type": "unload_model"})
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]
            if self.named:
                headers.append((MODEL_UNLOADED_HEADER.encode(), self.model_id.encode()))
            await send({"type": "http.response.start", "status": 200, "headers": headers})
            await send({"type": "http.response.body", "body": payload})
            return
        return await self.engine(scope, receive, send)


def test_an_accepted_unload_keeps_the_row_until_its_future_is_retrieved(tmp_path):
    """Catches the gateway dropping the row on unload's 200: the session listing goes empty while the engine still
    holds the model, and the orphan sweep then queues that live model for deletion."""
    async def main():
        h = Harness(str(tmp_path))
        engine = UnloadEngine(h.engine, named=True)
        try:
            async with serve_uds(engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                created = await h.post_json("/api/v1/create_model", _create(sid))
                assert created.status_code == 200, created.text
                model_id = created.json()["model_id"]
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [model_id]
                unload = await h.post_json("/api/v1/unload_model", {"model_id": model_id})
                assert unload.status_code == 200, unload.text
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [model_id]
                polled = await h.post_json("/api/v1/retrieve_future", {"request_id": engine.request_id})
                assert polled.status_code == 200, polled.text
                assert MODEL_UNLOADED_HEADER.lower() not in polled.headers
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())


def test_a_completed_unload_poll_stands_when_the_state_server_is_away(tmp_path, monkeypatch):
    """Catches last_request of a completed unload running outside _record: while the state server is away the poll
    then answers 503 in place of the engine's 200."""
    async def main():
        h = Harness(str(tmp_path))
        engine = UnloadEngine(h.engine, named=True)
        try:
            async with serve_uds(engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                created = await h.post_json("/api/v1/create_model", _create(sid))
                assert created.status_code == 200, created.text
                model_id = created.json()["model_id"]
                unload = await h.post_json("/api/v1/unload_model", {"model_id": model_id})
                assert unload.status_code == 200, unload.text
                real, errors = h.gateway.store.last_request, [StateUnavailable("gone")]

                async def last_request(mid):
                    if errors:
                        raise errors.pop()
                    return await real(mid)
                monkeypatch.setattr(h.gateway.store, "last_request", last_request)
                polled = await asyncio.wait_for(
                    h.post_json("/api/v1/retrieve_future", {"request_id": engine.request_id}), 0.9)
                assert polled.status_code == 200, polled.text
                await asyncio.wait(h.gateway._owed, timeout=5)
                assert not errors
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())


def test_an_unload_the_engine_does_not_hold_still_drops_the_row(tmp_path):
    """Catches keeping the row after unload's 404: the session would list a model the engine never had."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                created = await h.post_json("/api/v1/create_model", _create(sid))
                model_id = created.json()["model_id"]
                h.engine.gone.add(model_id)
                # RecordingEngine answers unload with 200 {"ok": true}; a 404 is the engine's unknown-model answer
                h.engine.answers["/api/v1/unload_model"] = 404
                r = await h.post_json("/api/v1/unload_model", {"model_id": model_id})
                assert r.status_code == 404, r.text
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())


def test_delete_model_still_drops_the_row_on_the_engine_2xx(tmp_path):
    """Catches treating delete like unload: delete is synchronous, so its 2xx is the model gone."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                created = await h.post_json("/api/v1/create_model", _create(sid))
                model_id = created.json()["model_id"]
                r = await h.post_json("/api/v1/delete_model", {"model_id": model_id})
                assert r.status_code == 200, r.text
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())
