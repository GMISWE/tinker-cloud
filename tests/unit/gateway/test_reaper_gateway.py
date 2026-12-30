"""The session reaper runs in the gateway: a session silent past the timeout has its models deleted on
the engine, and failed deletes remain queued for another tick."""
import asyncio
import logging

import orjson
import pytest

from .support import MODEL, Harness, run, serve_uds


def _create(session_id: str) -> dict:
    return {"session_id": session_id, "model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}}


def test_an_expired_session_has_its_models_deleted_on_the_engine(tmp_path):
    async def main():
        h = Harness(str(tmp_path), session_timeout_s=0.6, session_reap_interval_s=0.1)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                await h.gateway.start()
                quiet, live = await h.create_session(), await h.create_session()
                m_quiet = (await h.post_json("/api/v1/create_model", _create(quiet))).json()["model_id"]
                m_live = (await h.post_json("/api/v1/create_model", _create(live))).json()["model_id"]
                for _ in range(6):
                    await asyncio.sleep(0.2)
                    assert (await h.post_json("/api/v1/session_heartbeat", {"session_id": live})).status_code == 200
                deletes = [orjson.loads(q["body"])["model_id"] for q in h.engine.requests if q["path"] == "/api/v1/delete_model"]
                assert deletes == [m_quiet], deletes                      # within 2× the timeout; the live session's model untouched
                assert h.store.get_session(quiet) is None and h.store.model_ids() == [m_live]
                assert (await h.get(f"/api/v1/sessions/{live}")).json()["training_run_ids"] == [m_live]
                # the gateway stops: the engine's models stay (it keeps training through a gateway restart)
                await h.gateway.stop()
                assert [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"] and len(
                    [q for q in h.engine.requests if q["path"] == "/api/v1/delete_model"]) == 1
        finally:
            await h.close()
    run(main())


def test_a_model_created_by_load_is_deleted_with_its_session(tmp_path):
    """create-via-load's id is the SDK's `{session}:train:{seq}`, which names no engine: the delete goes to
    the only engine, as the load that created the model did, and is sent once."""
    async def main():
        h = Harness(str(tmp_path), session_timeout_s=0.2, session_reap_interval_s=0.05)
        deleted = asyncio.Event()

        def on_delete(request):
            if request["path"] == "/api/v1/delete_model":
                deleted.set()

        h.engine.on_request = on_delete
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                r = await h.post_json("/api/v1/load_weights", {"session_id": sid, "model_seq_id": 0,
                                                               "path": f"tinker://{MODEL}/weights/s"})
                assert r.status_code == 200, r.text
                model_id = f"{sid}:train:0"
                assert h.store.model_ids() == [model_id]
                await h.gateway.start()
                await asyncio.wait_for(deleted.wait(), timeout=2)
                await asyncio.sleep(0.2)   # more ticks: a confirmed delete is not sent again
                deletes = [orjson.loads(q["body"])["model_id"] for q in h.engine.requests if q["path"] == "/api/v1/delete_model"]
                assert deletes == [model_id], deletes
                assert h.store.get_session(sid) is None and h.store.claim_expired(-1) == []
        finally:
            await h.close()
    run(main())


def test_a_failed_engine_delete_is_retried(tmp_path):
    async def main():
        h = Harness(str(tmp_path), session_timeout_s=0.2, session_reap_interval_s=0.05)
        deletes = []
        retried = asyncio.Event()

        def fail_first_delete(request):
            if request["path"] != "/api/v1/delete_model":
                return
            deletes.append(orjson.loads(request["body"])["model_id"])
            if len(deletes) == 1:
                h.engine.answers[request["path"]] = 500
            else:
                h.engine.answers.pop(request["path"], None)
                retried.set()

        h.engine.on_request = fail_first_delete
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                session_id = await h.create_session()
                model_id = (await h.post_json("/api/v1/create_model", _create(session_id))).json()["model_id"]
                await h.gateway.start()
                await asyncio.wait_for(retried.wait(), timeout=2)
                await asyncio.sleep(0.1)
                assert deletes == [model_id, model_id]
                assert h.store.get_session(session_id) is None
        finally:
            await h.close()
    run(main())


def test_a_failed_reap_is_durable_and_not_claimed_twice(tmp_path):
    from .sync_store import SessionStore

    path = tmp_path / "sessions.db"
    first, second = SessionStore(path), SessionStore(path)
    session_id = first.create_session([], {}, "t", None)
    model_id = "model_fake_0123456789abcdef"
    first.add_model(session_id, model_id, 0, "fake/tiny", "fake")
    first.settle_model(model_id, True)   # the engine accepted the create before the session expired
    claimed = [(f"session {session_id} expired", [model_id])]
    assert first.claim_expired(-1) == claimed
    assert second.claim_expired(-1) == []
    first.retry_reap(model_id)
    first.close()
    second.close()
    reopened = SessionStore(path)
    assert reopened.claim_expired(-1) == claimed
    reopened.remove_model(model_id)
    reopened.close()


def test_a_claim_its_worker_never_settled_is_taken_again_once_stale(tmp_path):
    """A worker killed mid-free neither acknowledges nor releases its claim: the claim stands for the
    lease, then the model is claimed again, and that claim stands in turn."""
    from .sync_store import SessionStore

    path = tmp_path / "sessions.db"
    killed = SessionStore(path)
    session_id = killed.create_session([], {}, "t", None)
    model_id = "model_fake_0123456789abcdef"
    killed.add_model(session_id, model_id, 0, "fake/tiny", "fake")
    killed.settle_model(model_id, True)   # the engine accepted the create before the session expired
    claimed = [(f"session {session_id} expired", [model_id])]
    assert killed.claim_expired(-1) == claimed
    killed.close()   # no remove_model, no retry_reap: the worker is gone
    survivor = SessionStore(path)
    assert survivor.claim_expired(-1) == []
    assert survivor.claim_expired(-1, lease_s=0) == claimed   # the lease runs out
    assert survivor.claim_expired(-1) == []
    survivor.remove_model(model_id)
    survivor.close()


def test_a_late_failure_releases_only_its_own_claim(tmp_path):
    """Worker A's delete outlives the lease and worker B claims the model again. A's failure, when it
    comes, leaves B's claim standing, so no third delete goes out; B's own failure releases it."""
    from .sync_store import SessionStore

    path = tmp_path / "sessions.db"
    a, b = SessionStore(path), SessionStore(path)
    session_id = a.create_session([], {}, "t", None)
    model_id = "model_fake_0123456789abcdef"
    a.add_model(session_id, model_id, 0, "fake/tiny", "fake")
    a.settle_model(model_id, True)   # the engine accepted the create before the session expired
    claimed = [(f"session {session_id} expired", [model_id])]
    assert a.claim_expired(-1) == claimed
    assert b.claim_expired(-1, lease_s=0) == claimed   # A's delete is still running when the lease runs out
    a.retry_reap(model_id)
    assert a.claim_expired(-1) == [] and b.claim_expired(-1) == []
    b.retry_reap(model_id)
    assert a.claim_expired(-1) == claimed
    a.remove_model(model_id)
    a.close()
    b.close()


def test_two_workers_free_each_expired_model_once(tmp_path):
    """Two gateways over one store file stand in for two workers; a claim is one transaction."""

    async def main():
        timing = {"session_timeout_s": 0.5, "session_reap_interval_s": 0.05}
        a = Harness(str(tmp_path), **timing)
        b = Harness(str(tmp_path / "b"), **timing)
        try:
            (tmp_path / "b").mkdir()
            async with serve_uds(a.engine, a.engine_socket):
                await a.register()
                b.registry.register("fake", "fake", [], a.engine_socket, 4242, False, [])
                sid = await a.create_session()
                models = [(await a.post_json("/api/v1/create_model", {**_create(sid), "model_seq_id": i})).json()["model_id"] for i in range(3)]
                await a.gateway.start()
                await b.gateway.start()
                await asyncio.sleep(1.2)
                deletes = sorted(orjson.loads(q["body"])["model_id"] for q in a.engine.requests if q["path"] == "/api/v1/delete_model")
                assert deletes == sorted(models), deletes   # each once, through whichever worker claimed the session
                assert a.store.model_ids() == [] and b.store.model_ids() == []
        finally:
            await a.close()
            await b.close()
    run(main())


def test_a_delete_in_progress_409_is_retried(tmp_path):
    """Protocol pin for the engine's 409 "delete in progress": the gateway must read it as not confirmed,
    release the claim and delete again later. Counting a 409 as confirmed would drop the reap row while
    the engine's delete can still fail."""
    async def main():
        h = Harness(str(tmp_path), session_timeout_s=0.2, session_reap_interval_s=0.05)
        deletes = []
        retried = asyncio.Event()

        def busy_first_delete(request):
            if request["path"] != "/api/v1/delete_model":
                return
            deletes.append(orjson.loads(request["body"])["model_id"])
            if len(deletes) == 1:
                h.engine.answers[request["path"]] = 409
            else:
                h.engine.answers.pop(request["path"], None)
                retried.set()

        h.engine.on_request = busy_first_delete
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                session_id = await h.create_session()
                model_id = (await h.post_json("/api/v1/create_model", _create(session_id))).json()["model_id"]
                await h.gateway.start()
                await asyncio.wait_for(retried.wait(), timeout=2)
                await asyncio.sleep(0.1)
                assert deletes == [model_id, model_id]
                assert h.store.claim_expired(-1) == []   # the second delete settled it
        finally:
            await h.close()
    run(main())


def test_a_tick_logs_only_the_frees_it_starts(caplog):
    """A claim re-taken while its free is still in flight starts no free; the tick used to log
    "freeing 1 model(s)" for it all the same."""
    from training.gateway.reaper import ModelReaper

    async def main():
        stuck = asyncio.Event()
        calls = []

        async def free(model_id: str, reason: str) -> None:
            calls.append(model_id)
            await stuck.wait()

        reaper = ModelReaper(free)
        with caplog.at_level(logging.WARNING, logger="training.gateway.reaper"):
            assert reaper.tick([("session s expired", ["m"])], live={"m"}) == 1
            await asyncio.sleep(0)
            assert [r.getMessage() for r in caplog.records] == ["session s expired: freeing 1 model(s)"]
            caplog.clear()
            assert reaper.tick([("session s expired", ["m"])], live={"m"}) == 0   # the lease ran out; the free still runs
            await asyncio.sleep(0)
            assert caplog.records == []
        assert calls == ["m"]
        stuck.set()
        await asyncio.sleep(0)
    run(main())


@pytest.mark.parametrize("base_model_only", [False, True])
def test_reaped_sampler_metadata_does_not_survive_in_either_worker_cache(tmp_path, base_model_only):
    """A warm routing cache must not keep metadata alive after the reaper deletes its state row."""
    async def main():
        a = Harness(str(tmp_path))
        (tmp_path / "b").mkdir()
        b = Harness(str(tmp_path / "b"), registry=a.registry)
        try:
            async with serve_uds(a.engine, a.engine_socket):
                await a.register(base_model_sampling=True)
                sid = await a.create_session()
                if base_model_only:
                    a.engine.target = {"model_id": None, "pinned_version": None, "base_model": "fake/tiny"}
                    target = {"base_model": "fake/tiny"}
                else:
                    made = await a.post_json("/api/v1/create_model", _create(sid))
                    assert made.status_code == 200, made.text
                    model_id = made.json()["model_id"]
                    a.engine.target = {"model_id": model_id, "pinned_version": 3, "base_model": "fake/tiny"}
                    target = {"model_path": f"tinker://{model_id}/sampler_weights/s"}
                made = await a.post_json("/api/v1/create_sampling_session",
                                         {"session_id": sid, "sampling_session_seq_id": 0, **target})
                assert made.status_code == 200, made.text
                sampler_id = made.json()["sampling_session_id"]
                for worker in (a, b):
                    sampled = await worker.post_json("/api/v1/asample", {
                        "sampling_session_id": sampler_id, "prompt": {"tokens": [1, 2]},
                        "num_samples": 1, "sampling_params": {"max_tokens": 1},
                    })
                    assert sampled.status_code == 200, sampled.text
                    metadata = await worker.get(f"/api/v1/samplers/{sampler_id}")
                    assert metadata.status_code == 200, metadata.text
                    assert metadata.json() == {"sampler_id": sampler_id, "base_model": "fake/tiny",
                                                "model_path": target.get("model_path")}

                finished = await a.post_json(f"/api/v1/sessions/{sid}/finish", {"reason": {"type": "success"}})
                assert finished.status_code == 200, finished.text
                for worker in (a, b):
                    assert (await worker.get(f"/api/v1/samplers/{sampler_id}")).status_code == 200
                await a.gateway.store.claim_expired(-1)
                assert await a.gateway.store.get_session(sid) is None
                assert await a.gateway.store.load_sampler(sampler_id) is None
                for worker in (a, b):
                    joined = await worker.post_json("/api/v1/join_sampling_session", {"sampling_session_id": sampler_id})
                    assert joined.status_code == 404, joined.text
                    for _ in range(10):
                        metadata = await worker.get(f"/api/v1/samplers/{sampler_id}")
                        assert metadata.status_code == 404, metadata.text
        finally:
            await b.close()
            await a.close()
    run(main())
