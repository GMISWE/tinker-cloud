"""Checkpoints of an engine that starts no more, once another engine's start took them over."""
import contextlib
import os

import pytest

from training.checkpoints import CheckpointRef
from training.config import EngineEntry, EnginesTable
from training.state import json_records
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


async def _delete(h):
    return await h.sdk.delete(f"{BASE}/weights/wb", headers={"X-API-Key": API_KEY})


async def _load(h, sid=None, **more):
    return await h.post_json("/api/v1/load_weights", {"session_id": sid or await h.create_session(), "model_seq_id": 0,
                                                      "path": f"tinker://{MB}/weights/wb", "optimizer": False, **more})


@pytest.mark.parametrize("engines", [None, _table(a=["fake/a"], b=["fake/b"])], ids=["no-table", "two"])
def test_the_records_name_the_engine_of_a_run_whose_id_and_session_do_not(tmp_path, engines):
    """A model made from a checkpoint has an id with no engine in it; its session is gone. Catches a final 404, or a
    503 that names no engine, for its listed checkpoint."""
    async def main():
        loaded = "s0:train:3"
        b = Written(tmp_path, "b")
        await b.run(loaded, "2026-01-01T00:00:00")
        await b.save(loaded, "w")
        h = Harness(str(tmp_path), engines=engines, storage=storage(tmp_path))
        delete = f"/api/v1/training_runs/{loaded}/checkpoints/weights/w"
        try:
            for others in ([], ["a"]) if engines else ([],):
                for name in others:
                    assert (await h.register(name, os.path.join(str(tmp_path), f"{name}.1.sock"))).status_code == 200
                for r in (await h.sdk.delete(delete, headers={"X-API-Key": API_KEY}),
                          await _load(h, path=f"tinker://{loaded}/weights/w")):
                    assert r.status_code == 503 and "'b'" in r.json()["error"], (others, r.text)
            served, socket = RecordingEngine(), os.path.join(str(tmp_path), "b.1.sock")
            async with serve_uds(served, socket):
                assert (await h.register("b", socket)).status_code == 200
                assert (await h.sdk.delete(delete, headers={"X-API-Key": API_KEY})).status_code == 200
                assert (await _load(h, path=f"tinker://{loaded}/weights/w")).status_code == 200
                assert len(served.requests) == 2
        finally:
            await h.close()
    run(main())


def test_a_load_from_such_a_run_goes_to_the_engine_of_its_base_model(tmp_path):
    """Its engine is retired. Catches the new model made on the keeper, which does not serve its base model."""
    async def main():
        loaded = "s0:train:3"
        async with _after(tmp_path, _table(a=["fake/a"], c=["fake/b"]), ["a", "c"]) as (h, served):
            b = Written(tmp_path, "b")
            await b.run(loaded, "2026-01-01T00:00:00")
            await b.save(loaded, "w")
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            assert (await _load(h, path=f"tinker://{loaded}/weights/w")).status_code == 200
            assert [len(served[name].requests) for name in ("a", "c")] == [0, 1]
    run(main())


def test_records_taken_over_during_a_lookup_are_not_missed(tmp_path, monkeypatch):
    """An engine imports before it registers. Catches a final 404 for a checkpoint imported between the two reads."""
    async def main():
        h = Harness(str(tmp_path), engines=_table(a=["fake/a"], b=["fake/b"]), storage=storage(tmp_path))

        async def imported_now(_records, _storage):
            b = Written(tmp_path, "b")
            await b.run(MB, "2026-01-01T00:00:00")
            await b.save(MB, "wb")
            return []
        monkeypatch.setattr(json_records, "waiting", imported_now)
        try:
            assert (await _delete(h)).status_code == 503
        finally:
            await h.close()
    run(main())


def test_a_run_with_no_checkpoint_left_is_404_while_no_engine_is_registered(tmp_path):
    """Catches a resent delete, whose first answer was lost, retried until some engine registers."""
    async def main():
        h = Harness(str(tmp_path), engines=_table(a=["fake/a"], b=["fake/b"]), storage=storage(tmp_path))
        try:
            assert await _change(h) == [404] * 3 and (await _load(h)).status_code == 404
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("engines", [None, _table(a=None), _table(a=["fake/a"], c=["fake/b"])], ids=["no-table", "one", "two"])
def test_the_engine_that_keeps_them_now_deletes_and_expires_them(tmp_path, engines):
    """Catches a checkpoint that is listed and answers its delete 503 or 404 for ever."""
    async def main():
        up = ["a"] if engines is None or len(engines.entries) == 1 else ["a", "c"]
        async with _after(tmp_path, engines, up) as (h, served):
            refused = [await _delete(h), await _load(h)]   # b may still run: nobody took them over
            assert await _change(h) == [503] * 3 and all(e.requests == [] for e in served.values())
            assert all(r.status_code == 503 and "'b'" in r.json()["error"] and MB in r.json()["error"] for r in refused)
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
            assert (await _load(h)).status_code == 200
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


def test_a_load_waits_for_the_engine_that_serves_the_base_model_while_the_keeper_is_up(tmp_path):
    """Catches the model made on the keeper, which does not serve its base model."""
    async def main():
        async with _after(tmp_path, _table(a=["fake/a"], c=["fake/b"]), ["a", "c"]) as (h, served):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            h.registry.mark_down(h.registry.get("c"))
            r = await _load(h)
            assert r.status_code == 503 and "'c'" in r.json()["error"], r.text
            assert served["a"].requests == [] and served["c"].requests == []
    run(main())


def test_while_the_engine_that_keeps_them_is_down_the_answer_is_503_naming_it(tmp_path):
    async def main():
        async with _after(tmp_path, _table(a=["fake/a"], c=["fake/b"]), ["a", "c"]) as (h, served):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            h.registry.mark_down(h.registry.get("a"))
            r = await _delete(h)
            assert r.status_code == 503 and "'a'" in r.json()["error"] and MB in r.json()["error"], r.text
    run(main())


@pytest.mark.parametrize("engines", [None, _table(a=["fake/a"], c=["fake/b"])], ids=["no-table", "two"])
def test_an_engine_that_keeps_them_and_just_died_is_503_not_404(tmp_path, engines):
    """Its row still says UP. Catches the second decision, after the refused connect, made by the old engine's name."""
    async def main():
        async with _after(tmp_path, engines, []) as (h, _):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            for name in ["a"] if engines is None else ["a", "c"]:
                assert (await h.register(name, os.path.join(str(tmp_path), f"{name}.gone.sock"))).status_code == 200
            assert (await _delete(h)).status_code == 503 and (await _load(h)).status_code == 503
            assert (await _delete(h)).status_code == 503
    run(main())


def test_an_engine_that_keeps_them_and_is_not_registered_is_503_with_no_table_too(tmp_path):
    """It takes them over in its start, before it registers. Catches a final 404 for a checkpoint that is listed."""
    async def main():
        async with _after(tmp_path, None, []) as (h, _):
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            r = await _delete(h)
            assert r.status_code == 503 and "'a'" in r.json()["error"], r.text
    run(main())


def test_one_whose_run_has_no_record_is_deleted_too(tmp_path):
    """Checkpoints older than the run records are listed with no base model."""
    async def main():
        async with _after(tmp_path, None, ["a"]) as (h, served):
            records = Records(os.environ["TINKERCLOUD_STATE_URL"])
            await records.delete_run(await records.run(MB))
            await records.adopt("b", "a")
            assert await _change(h) == [200] * 3 and len(served["a"].requests) == 3
    run(main())


def test_a_delete_sent_again_after_it_was_done_is_404(tmp_path):
    """The answer was lost. Catches a 503 that the SDK sends again until it gives up."""
    async def main():
        async with _after(tmp_path, None, ["a"]) as (h, served):
            a = Written(tmp_path, "a")
            await a.records.adopt("b", "a")
            assert await a.store.delete(CheckpointRef.parse(f"tinker://{MB}/weights/wb"))
            r = await _delete(h)
            assert r.status_code == 404 and served["a"].requests == [], r.text
    run(main())


@pytest.mark.parametrize("accepted", [False, True], ids=["refused-connect", "accepted-then-died"])
def test_a_run_first_sent_to_the_engine_that_died_belongs_to_the_one_that_makes_it(tmp_path, accepted):
    """Catches a model that trains on one engine while the gateway sends its requests to the other."""
    async def main():
        async with _after(tmp_path, None, []) as (h, _):
            sid = await h.create_session()
            socket = os.path.join(str(tmp_path), "b.2.sock")
            assert (await h.register("b", socket)).status_code == 200
            if accepted:   # the client lost the answer, and b died before it made the model
                async with serve_uds(RecordingEngine(), socket):
                    assert (await _load(h, sid)).status_code == 200
                h.registry.mark_down(h.registry.get("b"))
            else:
                assert (await _load(h, sid)).status_code == 503
            await Records(os.environ["TINKERCLOUD_STATE_URL"]).adopt("b", "a")
            a = RecordingEngine()
            async with serve_uds(a, os.path.join(str(tmp_path), "a.1.sock")):
                assert (await h.register("a", os.path.join(str(tmp_path), "a.1.sock"))).status_code == 200
                assert (await _load(h, sid)).status_code == 200
                r = await h.post_json("/api/v1/optim_step", {"model_id": f"{sid}:train:0"})
                assert r.status_code == 200 and len(a.requests) == 2, r.text
    run(main())


@pytest.mark.parametrize("answer", [200, 400])
def test_a_second_load_of_one_id_does_not_take_the_model_from_an_engine_that_is_up(tmp_path, answer):
    """The checkpoints are of two engines. Catches the first engine's model losing its requests to the second."""
    async def main():
        async with _after(tmp_path, _table(b=["fake/b"], c=["fake/c"]), ["b", "c"]) as (h, served):
            sid = await h.create_session()
            assert (await _load(h, sid)).status_code == 200
            served["c"].answers["/api/v1/load_weights"] = answer
            assert (await _load(h, sid, path=f"tinker://{MB.replace('_b_', '_c_')}/weights/x")).status_code == answer
            assert (await h.post_json("/api/v1/optim_step", {"model_id": f"{sid}:train:0"})).status_code == 200
            assert [len(served[name].requests) for name in ("b", "c")] == [2, 1]
            assert h.store.engine_of_model(f"{sid}:train:0") == "b"
            h.store.remove_model(f"{sid}:train:0")   # unloaded: its checkpoints still route by what is remembered
            assert (await _load(h, sid, path=f"tinker://{MB.replace('_b_', '_c_')}/weights/x")).status_code == answer
            if answer == 400:
                assert h.store.engine_of_model(f"{sid}:train:0") == "b"
    run(main())
