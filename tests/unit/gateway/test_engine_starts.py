"""An engine that starts again, dies or refuses, and a gateway that lost its registry: whose the requests and the rows are."""
from datetime import datetime

import pytest

from .support import Harness, run, serve_uds
from .test_adopted_checkpoints import _after as after, _load as load, _table as table
from .test_engine_table import MB
from .test_hot_path import PROMPT
from .test_reap_orphans import ORPHAN, _harness, _later


def test_a_request_on_a_replaced_row_does_not_keep_later_ones_from_the_new_start(tmp_path):
    """Catches a client of the engine's last start kept under its name: every later request fails, on a live engine."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            await h.register()
            old = h.registry.get("fake")
            h.registry.register("fake", old.backend, old.gpus, old.socket + ".2", old.pid + 1, False, [])
            pool = h.gateway.pool
            stale = pool.client_for(old)   # a request decided before the engine registered again
            new = pool.client_for(h.registry.get("fake"))
            assert new is not stale and pool.client_for(h.registry.get("fake")) is new
        finally:
            await h.close()
    run(main())


def test_a_failed_create_is_dropped_by_a_gateway_that_lost_its_registry(tmp_path):
    """Catches a 404 for "engine is not registered": the engine reads it as "no such row", and the row stays."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            sid = await h.create_session()
            h.store.add_model(sid, "model_fake_0123456789abcdef", 0, "fake/tiny", "fake")
            assert h.registry.rows() == []
            assert (await h.control.delete("/engines/fake/models/model_fake_0123456789abcdef")).status_code == 204
            assert h.store.session_of_model("model_fake_0123456789abcdef") is None
        finally:
            await h.close()
    run(main())


def test_a_load_an_engine_refused_does_not_name_it_the_models(tmp_path):
    """Catches the row of a model whose engine died moved to one that refuses it: the engine that makes it next is up, and
    its requests go to the other."""
    async def main():
        async with after(tmp_path, table(b=["fake/b"], c=["fake/c"], d=["fake/d"]), ["b", "c", "d"]) as (h, served):
            sid = await h.create_session()
            model_id = f"{sid}:train:0"
            assert (await load(h, sid)).status_code == 200
            h.registry.mark_down(h.registry.get("b"))
            served["c"].answers["/api/v1/load_weights"] = 400
            for name, answer in (("c", 400), ("d", 200)):
                assert (await load(h, sid, path=f"tinker://{MB.replace('_b_', f'_{name}_')}/weights/x")).status_code == answer
            assert h.store.engine_of_model(model_id) == "d"
    run(main())


def test_an_engine_of_an_earlier_release_is_named_and_does_not_end_the_sweep(tmp_path, caplog):
    """Catches its timestamp without an offset raising TypeError: the engines after it are then never swept."""
    async def main():
        h = _harness(tmp_path)
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                h.engine.model_ids, h.engine.created_at = [ORPHAN], {ORPHAN: _later(1)}
                h.engine.now = datetime.now
                await h.gateway.queue_orphans()
                assert "Engine fake reports a time with no offset" in caplog.text
        finally:
            await h.close()
    run(main())


async def _loaded_and_sampled(h, served):
    """A model loaded on engine c and a sampler of it: (session, sampler's sample call)."""
    sid = await h.create_session()
    assert (await load(h, sid, path=f"tinker://{MB.replace('_b_', '_c_')}/weights/x")).status_code == 200
    model_id = f"{sid}:train:0"
    served["c"].target["model_id"] = model_id
    made = await h.post_json("/api/v1/create_sampling_session", {"session_id": sid, "sampling_session_seq_id": 0,
                                                                  "model_path": f"tinker://{model_id}/sampler_weights/s"})
    assert made.status_code == 200, made.text
    body = {**PROMPT, "sampling_session_id": made.json()["sampling_session_id"]}
    return sid, lambda: h.post_json("/api/v1/asample", body)


def test_a_warm_sampler_of_a_loaded_model_costs_no_call_to_the_state_server(tmp_path):
    """Catches a read of the model's engine for every sample: its id names none, so an outage would stop it."""
    async def main():
        async with after(tmp_path, table(b=["fake/b"], c=["fake/c"]), ["c"]) as (h, served):
            _, sample = await _loaded_and_sampled(h, served)
            calls = h.count_calls()
            for _ in range(3):
                assert (await sample()).status_code == 200
            assert calls == [0]
    run(main())


def _start_again(h, name, socket):
    old = h.registry.get(name)
    h.registry.register(name, old.backend, old.gpus, socket, old.pid, False, [])


@pytest.mark.parametrize("how", ["is down", "started again"])
def test_a_warm_sampler_follows_its_model_from_an_engine_that_ended(tmp_path, how):
    """Catches a sampler kept on the engine that made it, whose process is gone; and one that follows its model with a call
    to the state server for every later sample."""
    async def main():
        async with after(tmp_path, table(b=["fake/b"], c=["fake/c"], d=["fake/d"]), ["c", "d"]) as (h, served):
            sid, sample = await _loaded_and_sampled(h, served)
            if how == "is down":
                h.registry.mark_down(h.registry.get("c"))
            else:
                _start_again(h, "c", str(tmp_path / "c.2.sock"))
            await h.gateway.store.move_model(f"{sid}:train:0", "d")
            before = len(served["d"].requests)
            assert (await sample()).status_code == 200
            calls = h.count_calls()
            assert (await sample()).status_code == 200
            assert calls == [0]
            assert [r["path"] for r in served["d"].requests[before:]] == ["/api/v1/asample"] * 2
    run(main())


@pytest.mark.parametrize("bound", ["when made", "after its engine ended"])
def test_every_worker_keeps_a_sampler_on_one_running_engine(tmp_path, bound):
    """Catches a sample and the poll for it on two engines: the poll's engine knows no such sampler and answers an empty
    200 for ever. The engine registers again, as after a lost heartbeat; the model was deleted and loaded elsewhere."""
    async def main():
        async with after(tmp_path, table(b=["fake/b"], c=["fake/c"], d=["fake/d"], e=["fake/e"]), ["c", "d", "e"]) as (h, served):
            sid, sample = await _loaded_and_sampled(h, served)
            name, model_id = "c", f"{sid}:train:0"
            if bound == "after its engine ended":
                h.registry.mark_down(h.registry.get("c"))
                await h.gateway.store.move_model(model_id, "e")
                name = "e"
            assert (await sample()).status_code == 200
            _start_again(h, name, h.registry.get(name).socket)
            await h.gateway.store.move_model(model_id, "d")
            before = len(served[name].requests)
            assert (await sample()).status_code == 200
            h.gateway.samplers._cache.clear()   # as in another worker
            assert (await sample()).status_code == 200
            assert [r["path"] for r in served[name].requests[before:]] == ["/api/v1/asample"] * 2
    run(main())
