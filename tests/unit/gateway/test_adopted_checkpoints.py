"""Checkpoints of an engine that starts no more, once another engine's start took them over."""
import contextlib
import os

import pytest

from training.config import EngineEntry, EnginesTable
from training.state.records import Records

from .support import API_KEY, Harness, RecordingEngine, run, serve_uds
from .test_durable_records import Written, storage
from .test_engine_table import MB

BASE = f"/api/v1/training_runs/{MB}/checkpoints"


def _table(**base_models):
    return EnginesTable(entries=[EngineEntry(name=name, backend="fake", base_models=models) for name, models in base_models.items()])


@contextlib.asynccontextmanager
async def _after(tmp_path, engines, up):
    """Engine b trained `fake/b` and saved; then the engines `up` run in its place, and the first took over what b left."""
    b = Written(tmp_path, "b")
    await b.run(MB, "2026-01-01T00:00:00")
    await b.save(MB, "wb")
    h = Harness(str(tmp_path), engines=engines, storage=storage(tmp_path))
    served = {name: RecordingEngine() for name in up}
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(h.close)
        if engines is None:   # the one engine was b, which was killed: its row stays, DOWN
            assert (await h.register("b", os.path.join(str(tmp_path), "gone.sock"))).status_code == 200
            h.registry.mark_down(h.registry.get("b"))
        for name, engine in served.items():
            socket = os.path.join(str(tmp_path), f"{name}.1.sock")
            await stack.enter_async_context(serve_uds(engine, socket))
            assert (await h.register(name, socket)).status_code == 200
        yield h, served


async def _change(h):
    key = {"X-API-Key": API_KEY}
    return [(await h.sdk.delete(f"{BASE}/weights/wb", headers=key)).status_code,
            (await h.sdk.delete(f"{BASE}/wb?checkpoint_type=training", headers=key)).status_code,
            (await h.sdk.put(f"{BASE}/weights/wb/ttl", headers=key, json={"ttl_seconds": 3600})).status_code]


async def _load(h, **more):
    return await h.post_json("/api/v1/load_weights", {"session_id": await h.create_session(), "model_seq_id": 0,
                                                      "path": f"tinker://{MB}/weights/wb", "optimizer": False, **more})


@pytest.mark.parametrize("engines", [None, _table(a=None), _table(a=["fake/a"], c=["fake/b"])], ids=["no-table", "one", "two"])
def test_the_engine_that_keeps_them_now_deletes_and_expires_them(tmp_path, engines):
    """Catches a checkpoint that is listed and answers its delete 503 or 404 for ever."""
    async def main():
        up = ["a"] if engines is None or len(engines.entries) == 1 else ["a", "c"]
        async with _after(tmp_path, engines, up) as (h, served):
            before = 503 if engines is None else 404
            assert await _change(h) == [before] * 3 and served["a"].requests == []
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            assert await _change(h) == [200] * 3   # the recording engine's answer
            assert len(served["a"].requests) == 3 and all(e.requests == [] for n, e in served.items() if n != "a")
            # what went with b's process is still gone
            r = await h.post_json("/api/v1/optim_step", {"model_id": MB})
            assert r.status_code == 404 and "'b'" in r.json()["error"], r.text
            assert (await _load_into(h)).status_code == 404
    run(main())


async def _load_into(h):
    return await h.post_json("/api/v1/load_weights", {"model_id": MB, "path": f"tinker://{MB}/weights/wb", "optimizer": False})


@pytest.mark.parametrize("engines,serving", [(None, "a"), (_table(a=None), "a"), (_table(a=["fake/a"], c=["fake/b"]), "c")],
                         ids=["no-table", "one", "two"])
def test_a_run_from_one_starts_on_the_engine_that_serves_its_base_model(tmp_path, engines, serving):
    """Catches a create on the engine that keeps the checkpoint, which does not serve the model."""
    async def main():
        async with _after(tmp_path, engines, sorted({"a", serving})) as (h, served):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            assert (await _load(h)).status_code == 200
            assert (await _load(h, base_model="fake/b")).status_code == 200
            assert {name: len(engine.requests) for name, engine in served.items()} == {"a": 0, serving: 2}
            assert len(h.store.model_ids()) == 2
    run(main())


def test_a_run_from_one_whose_base_model_no_engine_serves_is_400(tmp_path):
    async def main():
        async with _after(tmp_path, _table(a=["fake/a"], c=["fake/c"]), ["a", "c"]) as (h, served):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            r = await _load(h)
            assert r.status_code == 400 and "'fake/b' is not served here" in r.json()["error"], r.text
            assert served["a"].requests == served["c"].requests == [] and h.store.model_ids() == []
    run(main())


def test_while_the_engine_that_keeps_them_is_down_the_answer_is_503_naming_it(tmp_path):
    async def main():
        async with _after(tmp_path, _table(a=["fake/a"], c=["fake/b"]), ["a", "c"]) as (h, served):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            h.registry.mark_down(h.registry.get("a"))
            r = await h.sdk.delete(f"{BASE}/weights/wb", headers={"X-API-Key": API_KEY})
            assert r.status_code == 503 and "'a'" in r.json()["error"] and MB in r.json()["error"], r.text
    run(main())
