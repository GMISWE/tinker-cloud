"""The model registry is written at submit: the gateway mints the id, records the model under its
session before the engine answers, and drops the row when the engine has deleted the model or never had it."""
import asyncio
import os
import re

import orjson
import pytest

from training.gateway import app as gateway_app
from training.gateway.decide import Route
from training.gateway.forward import EngineUnreachable

from .support import API_KEY, MODEL, Harness, run, serve_uds

ID = re.compile(r"^model_fake_[0-9a-f]{16}$")


def _create(session_id: str) -> dict:
    return {"session_id": session_id, "model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}}


def test_unknown_session_is_404_before_the_engine_sees_anything(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                r = await h.post_json("/api/v1/create_model", _create("nope"))
                assert r.status_code == 404 and r.json()["error"] == "Session not found: nope", r.text
                assert h.engine.requests == []
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("reason", ["success", "errored", "interrupted"])
def test_finished_session_rejects_both_create_routes_but_keeps_existing_models(tmp_path, reason):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                create = _create(sid)
                original = await h.post_json("/api/v1/create_model", create)
                assert original.status_code == 200, original.text
                model_id = original.json()["model_id"]
                checkpoint = f"tinker://{MODEL}/weights/w"
                finished = await h.post_json(f"/api/v1/sessions/{sid}/finish", {"reason": {"type": reason}, "detail": "done"})
                assert finished.status_code == 200, finished.text
                for path, body in (
                    ("/api/v1/create_model", create),
                    ("/api/v1/create_model", {**create, "lora_config": {"rank": 4}}),
                    ("/api/v1/create_model", {**create, "model_seq_id": 1}),
                    ("/api/v1/load_weights", {"session_id": sid, "model_seq_id": 1, "path": checkpoint}),
                ):
                    rejected = await h.post_json(path, body)
                    assert rejected.status_code == 410, (path, rejected.text)
                    assert rejected.json()["error"] == f"Session finished ({reason}): {sid}"
                assert [r["path"] for r in h.engine.requests] == ["/api/v1/create_model"]
                loaded = await h.post_json("/api/v1/load_weights", {"model_id": model_id, "seq_id": 1, "path": checkpoint})
                assert loaded.status_code == 200, loaded.text
                assert h.engine.requests[-1]["path"] == "/api/v1/load_weights"
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [model_id]
        finally:
            await h.close()
    run(main())


def test_the_model_is_recorded_before_the_engine_answers_and_dropped_on_its_404(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        recorded_at_request = []
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                def at_request(_req):
                    session = h.store.get_session(sid)
                    recorded_at_request.append(session.model_ids if session is not None else None)
                h.engine.on_request = at_request
                r = await h.post_json("/api/v1/create_model", _create(sid))
                assert r.status_code == 200, r.text
                model_id = r.json()["model_id"]
                assert ID.match(model_id), model_id
                assert h.engine.requests[-1]["headers"]["x-model-id"] == model_id   # the engine creates it under this id
                assert orjson.loads(h.engine.requests[-1]["body"]) == _create(sid)   # the body is untouched
                assert recorded_at_request == [[model_id]]   # in the registry while the engine was still answering
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [model_id]
                # a second model sorts by seq id
                r2 = await h.post_json("/api/v1/create_model", {**_create(sid), "model_seq_id": 1})
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [model_id, r2.json()["model_id"]]
                # the engine never held it (its create failed): the delete gets the engine's 404 and the row goes
                h.engine.gone.add(model_id)
                r = await h.post_json("/api/v1/delete_model", {"model_id": model_id})
                assert r.status_code == 404
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [r2.json()["model_id"]]
                # a delete the engine performed drops the row too
                r = await h.post_json("/api/v1/delete_model", {"model_id": r2.json()["model_id"]})
                assert r.status_code == 200
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
                # a create that fails inside the engine's task: the engine reports it and the row goes at once
                r3 = (await h.post_json("/api/v1/create_model", {**_create(sid), "model_seq_id": 2})).json()["model_id"]
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [r3]
                assert (await h.control.delete(f"/engines/fake/models/{r3}")).status_code == 204
                assert (await h.control.delete(f"/engines/fake/models/{r3}")).status_code == 404
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())


def test_create_resend_uses_the_same_model_id_and_a_different_body_conflicts(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                path = "/api/v1/create_model"
                body = _create(sid)
                first = await h.post_json(path, body)
                assert first.status_code == 200, first.text
                retry = await h.post_json(path, dict(reversed(list(body.items()))))
                assert retry.status_code == 200 and retry.json() == first.json(), retry.text
                other = await h.post_json(path, {**body, "lora_config": {"rank": 4}})
                assert other.status_code == 409 and "model_seq_id 0" in other.json()["error"], other.text
                model_id = first.json()["model_id"]
                assert [r["headers"]["x-model-id"] for r in h.engine.requests if r["path"] == path] == [model_id, model_id]
                assert h.store.model_ids() == [model_id]
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("engine_name", ["fake", "replacement"])
def test_create_resend_after_gateway_503_when_the_first_connect_failed(tmp_path, engine_name):
    async def main():
        h = Harness(str(tmp_path), engines=None)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
            sid = await h.create_session()
            path = "/api/v1/create_model"
            first = await h.post_json(path, _create(sid))
            assert first.status_code == 503, first.text
            assert not [r for r in h.engine.requests if r["path"] == path]
            assert h.store.model_ids() == []
            socket = str(tmp_path / f"{engine_name}.sock")
            async with serve_uds(h.engine, socket):
                assert (await h.register(engine_name, socket)).status_code == 200
                retry = await h.post_json(path, _create(sid))
                assert retry.status_code == 200 and retry.json()["model_id"].startswith(f"model_{engine_name}_"), retry.text
                assert h.store.model_ids() == [retry.json()["model_id"]]
        finally:
            await h.close()
    run(main())


def test_a_refused_connect_does_not_release_an_earlier_unanswered_create(tmp_path, monkeypatch):
    forward = gateway_app.forward

    async def lose_answer(*args, **kwargs):
        await forward(*args, **kwargs)
        raise EngineUnreachable("create response lost")

    async def main():
        h = Harness(str(tmp_path), engines=None)
        try:
            sid = await h.create_session()
            path = "/api/v1/create_model"
            body = _create(sid)
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                with monkeypatch.context() as patch:
                    patch.setattr(gateway_app, "forward", lose_answer)
                    first = await h.post_json(path, body)
                assert first.status_code == 503, first.text
                model_id = h.engine.requests[-1]["headers"]["x-model-id"]
            refused = await h.post_json(path, body)
            assert refused.status_code == 503, refused.text
            assert h.store.model_ids() == [model_id]
            socket = str(tmp_path / "replacement.sock")
            async with serve_uds(h.engine, socket):
                assert (await h.register("replacement", socket)).status_code == 200
                retry = await h.post_json(path, body)
                assert retry.status_code == 503 and "'fake'" in retry.json()["error"], retry.text
                assert [r["path"] for r in h.engine.requests].count(path) == 1
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("live_model", [False, True], ids=["not-submitted", "future-expired"])
def test_a_create_400_releases_an_unanswered_sequence_only_if_not_submitted(tmp_path, monkeypatch, live_model):
    from training.api import create_app
    from training.config import TrainingConfig
    from training.utils import helpers

    async def main():
        h = Harness(str(tmp_path))
        monkeypatch.setattr(helpers, "_ENGINE_NAME", None)
        engine = create_app(TrainingConfig.from_env(
            {"backend": {"backend_type": "fake"}, "external_weights": {"url_signing_key": "k"}},
            environ={"TINKER_API_KEY": API_KEY, "METADATA_DIR": str(tmp_path / "meta"),
                     "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "checkpoints"),
                     "TINKERCLOUD_STATE_URL": os.environ["TINKERCLOUD_STATE_URL"]},
        ))
        forward = gateway_app.forward
        lost = None

        async def lose_answer(*args, **kwargs):
            nonlocal lost
            lost = await forward(*args, **kwargs)
            raise EngineUnreachable("create response lost")

        try:
            async with engine.router.lifespan_context(engine), serve_uds(engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                sid = await h.create_session()
                path = "/api/v1/create_model"
                valid = _create(sid)
                body = valid if live_model else {**valid, "optimizer_config": {"type": "unsupported"}}
                with monkeypatch.context() as patch:
                    patch.setattr(gateway_app, "forward", lose_answer)
                    first = await h.post_json(path, body)
                assert first.status_code == 503, first.text
                assert lost is not None and lost.status == (200 if live_model else 400)
                [model_id] = h.store.model_ids()

                if live_model:
                    request_id = orjson.loads(lost.body)["request_id"]
                    done = await h.post_json("/api/v1/retrieve_future", {"request_id": request_id})
                    assert done.status_code == 200 and done.json()["model_id"] == model_id, done.text
                    assert engine.state.futures_storage.cleanup_old_futures(max_age_hours=-1) == 1

                retry = await h.post_json(path, body)
                assert retry.status_code == 400, retry.text
                assert helpers.CREATE_NOT_SUBMITTED_HEADER not in retry.headers
                session = await h.get(f"/api/v1/sessions/{sid}")
                assert session.json()["training_run_ids"] == ([model_id] if live_model else [])
                if not live_model:
                    assert retry.json() == orjson.loads(lost.body)
                    corrected = await h.post_json(path, valid)
                    assert corrected.status_code == 200, corrected.text
        finally:
            await h.close()
    run(main())


def test_a_same_body_reservation_on_a_new_engine_makes_a_stale_route_retriable(tmp_path, monkeypatch):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                assert (await h.register()).status_code == 200
                sid = await h.create_session()
                decide = h.gateway.decider.decide

                async def reserve_after_route(*args):
                    decision = await decide(*args)
                    assert isinstance(decision, Route) and decision.record is not None
                    r = decision.record
                    model_id = r.model_id.replace("model_fake_", "model_replacement_", 1)
                    assert h.store.add_model(sid, model_id, r.model_seq_id, r.base_model, "replacement", r.create_hash) == model_id
                    return decision

                monkeypatch.setattr(h.gateway.decider, "decide", reserve_after_route)
                retry = await h.post_json("/api/v1/create_model", _create(sid))
                assert retry.status_code == 503, retry.text
                assert not h.engine.requests
        finally:
            await h.close()
    run(main())


def test_a_forged_model_id_header_is_dropped_and_the_minted_id_is_the_one_recorded(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                r = await h.post("/api/v1/create_model", orjson.dumps(_create(sid)),
                                 **{"content-type": "application/json", "X-Model-Id": "model_fake_feedfacefeedface"})
                assert r.status_code == 200, r.text
                minted = r.json()["model_id"]
                assert ID.match(minted) and minted != "model_fake_feedfacefeedface"
                raw = h.engine.requests[-1]["raw_headers"]
                assert [v for k, v in raw if k == "x-model-id"] == [minted], raw
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [minted]
        finally:
            await h.close()
    run(main())


def test_the_gateway_reads_the_body_as_the_engine_would(tmp_path):
    """`model_seq_id: "0"` is an int to the engine's request model, so it is to the gateway: the session
    is checked and the model recorded, exactly as for `0`."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                r = await h.post_json("/api/v1/create_model", {**_create("nope"), "model_seq_id": "0"})
                assert r.status_code == 404 and r.json()["error"] == "Session not found: nope", r.text
                assert h.engine.requests == []
                sid = await h.create_session()
                r = await h.post_json("/api/v1/create_model", {**_create(sid), "model_seq_id": "0"})
                assert r.status_code == 200, r.text
                assert h.engine.requests[-1]["headers"]["x-model-id"] == r.json()["model_id"]
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [r.json()["model_id"]]
        finally:
            await h.close()
    run(main())


def test_a_create_without_session_fields_is_the_engines_422(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                r = await h.post_json("/api/v1/create_model", {"base_model": "fake/tiny"})
                assert r.status_code == 200   # the recording engine answers 200; a real engine's pydantic says 422
                assert "x-model-id" not in h.engine.requests[-1]["headers"]
        finally:
            await h.close()
    run(main())


def test_a_refused_second_create_via_load_leaves_the_first_requests_row(tmp_path):
    """create-via-load records the SDK's own id `{session}:train:{seq}` at submit. The engine refusing
    the first request leaves no row; refusing another load naming the model (it exists) leaves the row
    the first wrote."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                load = {"session_id": sid, "model_seq_id": 0, "path": f"tinker://{MODEL}/weights/w"}
                h.engine.answers["/api/v1/load_weights"] = 400
                assert (await h.post_json("/api/v1/load_weights", load)).status_code == 400
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
                del h.engine.answers["/api/v1/load_weights"]
                assert (await h.post_json("/api/v1/load_weights", load)).status_code == 200
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [f"{sid}:train:0"]
                h.engine.answers["/api/v1/load_weights"] = 400   # "already exists"
                assert (await h.post_json("/api/v1/load_weights", {**load, "optimizer": True})).status_code == 400
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == [f"{sid}:train:0"]
        finally:
            await h.close()
    run(main())


def test_a_refused_load_racing_an_accepted_one_leaves_the_row(tmp_path):
    """Loads a and b create one model, `{session}:train:0`: a writes the row, both reach the engine,
    the engine accepts b and refuses a. The model is b's, so the row stays, whichever answer the
    gateway sees first."""
    async def main():
        h = Harness(str(tmp_path))
        release = {"a": asyncio.Event(), "b": asyncio.Event()}
        arrived = {"a": asyncio.Event(), "b": asyncio.Event()}

        def hold(request):
            if request["path"] != "/api/v1/load_weights":
                return None
            name = orjson.loads(request["body"])["path"].rsplit("/", 1)[1]
            arrived[name].set()
            return release[name].wait()
        h.engine.on_request = hold
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                for refused_first in (False, True):
                    for e in (*release.values(), *arrived.values()):
                        e.clear()
                    sid = await h.create_session()
                    load = {"session_id": sid, "model_seq_id": 0}
                    a = asyncio.create_task(h.post_json("/api/v1/load_weights", {**load, "path": f"tinker://{MODEL}/weights/a"}))
                    await arrived["a"].wait()   # a's row is written
                    b = asyncio.create_task(h.post_json("/api/v1/load_weights", {**load, "path": f"tinker://{MODEL}/weights/b"}))
                    await arrived["b"].wait()
                    for name, task, status in ([("a", a, 400), ("b", b, 200)] if refused_first else [("b", b, 200), ("a", a, 400)]):
                        if status == 400:
                            h.engine.answers["/api/v1/load_weights"] = 400   # the slot is b's
                        else:
                            h.engine.answers.pop("/api/v1/load_weights", None)
                        release[name].set()
                        assert (await task).status_code == status, (refused_first, name)
                    runs = (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"]
                    assert runs == [f"{sid}:train:0"], (refused_first, runs)
        finally:
            await h.close()
    run(main())


def test_a_resend_after_delete_of_the_model_leaves_no_row(tmp_path):
    """The gateway half of a resend after delete (the engine's "was deleted" 400 is pinned in
    tests/unit/engine/test_create_via_load.py): the gateway records the model again at submit, and the
    refusal must drop that row although a model of that id was accepted once before."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                model_id = f"{sid}:train:0"
                load = {"session_id": sid, "model_seq_id": 0, "path": f"tinker://{MODEL}/weights/w"}
                assert (await h.post_json("/api/v1/load_weights", load)).status_code == 200
                assert (await h.post_json("/api/v1/delete_model", {"model_id": model_id})).status_code == 200
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
                h.engine.answers["/api/v1/load_weights"] = 400   # "was deleted"
                assert (await h.post_json("/api/v1/load_weights", load)).status_code == 400
                assert (await h.get(f"/api/v1/sessions/{sid}")).json()["training_run_ids"] == []
        finally:
            await h.close()
    run(main())
