"""The gateway answers for the durable records of every engine, UP, DOWN or not registered, and never asks one."""
import asyncio
import contextlib
import json
import os
import threading
from pathlib import Path

import pytest

from training.checkpoints.kinds import CheckpointKind
from training.checkpoints.store import CheckpointSaveOptions, CheckpointStore
from training.gateway.app import build_faces
from training.gateway.registry import Registry
from training.config import StorageConfig
from training.state import json_records
from training.state.json_records import take_over_retired
from training.state.records import Records

from .support import API_KEY, ONE_ENGINE, Harness, config, run
from .test_engine_table import MA, MB, Two

SAVE = CheckpointSaveOptions(ttl_seconds=None, overwrite=True, user_metadata=None)
ADAMW = {"type": "adamw"}
READS = ["/api/v1/training_runs", "/api/v1/checkpoints", "/api/v1/billing/usage/checkpoints/current"]


def storage(tmp: Path, **more) -> dict:
    return {"checkpoint_base": str(tmp / "bytes"), "metadata_dir": str(tmp / "meta"), **more}


class Written:
    """What engine `name` records, and the bytes it leaves under `tmp`."""

    def __init__(self, tmp: Path, name: str) -> None:
        self.base_model = f"fake/{name}"
        self.records = Records(os.environ["TINKERCLOUD_STATE_URL"])
        self.store = CheckpointStore(tmp / "bytes", self.records, name)

    async def run(self, run_id: str, created_at: str, rank: int = 2) -> None:
        await self.records.save_run(run_id, {
            "model_id": run_id, "base_model": self.base_model, "lora_config": {"rank": rank}, "is_lora": rank > 0,
            "lora_rank": rank, "created_at": created_at, "last_request_time": created_at, "model_owner": "o", "corrupted": False})

    async def save(self, run_id: str, name: str, kind=CheckpointKind.WEIGHTS, size: int = 10):
        ticket = await self.store.begin_save(run_id, kind, name, options=SAVE, optimizer_config=ADAMW)
        (ticket.root / "w.bin").write_bytes(b"x" * size)
        await self.store.complete(ticket)
        return ticket


@contextlib.asynccontextmanager
async def _two(tmp_path):
    """Two engines with one run and one checkpoint each; b's are the newer."""
    a, b = Written(tmp_path, "a"), Written(tmp_path, "b")
    await a.run(MA, "2026-01-01T00:00:00")
    await a.save(MA, "wa", size=10)
    await b.run(MB, "2026-01-02T00:00:00", rank=0)
    await b.save(MB, "wb", size=30)
    t = Two(str(tmp_path), storage=storage(tmp_path))
    async with t.serving() as h:
        yield t, h, a, b


@pytest.mark.parametrize("state", ["both up", "b down", "b not registered"])
def test_every_engines_records_are_listed_whatever_its_state_and_no_engine_is_asked(tmp_path, state):
    """Catches a list that misses the runs of an engine that is DOWN or gone, and one asked of an engine."""
    async def main():
        async with _two(tmp_path) as (t, h, a, b):
            if state == "b down":
                t.down("b")
            elif state == "b not registered":
                assert (await h.control.delete("/engines/b", params={"socket": t.sock["b"]})).status_code == 204
            runs = (await h.get("/api/v1/training_runs")).json()
            assert [r["training_run_id"] for r in runs["training_runs"]] == [MB, MA] and runs["cursor"]["total_count"] == 2
            assert [r["lora_rank"] for r in runs["training_runs"]] == [None, 2]
            assert (await h.get("/api/v1/training_runs?limit=1&offset=1")).json()["training_runs"][0]["training_run_id"] == MA
            one = (await h.get(f"/api/v1/training_runs/{MB}")).json()
            assert one["last_checkpoint"]["tinker_path"] == f"tinker://{MB}/weights/wb"
            listed = (await h.get("/api/v1/checkpoints")).json()
            assert [c["tinker_path"] for c in listed["checkpoints"]] == [f"tinker://{MB}/weights/wb", f"tinker://{MA}/weights/wa"]
            assert [c["size_bytes"] for c in listed["checkpoints"]] == [30, 10] and listed["cursor"]["total_count"] == 2
            assert len((await h.get(f"/api/v1/training_runs/{MB}/checkpoints")).json()["checkpoints"]) == 1
            [usage] = (await h.get("/api/v1/billing/usage/checkpoints/current")).json()["data"]
            assert (usage["checkpoint_count"], usage["size_bytes"]) == (2, 40)
            info = await h.post_json("/api/v1/weights_info", {"tinker_path": f"tinker://{MB}/weights/wb"})
            assert info.json() == {"base_model": "fake/b", "is_lora": False, "lora_rank": None, "train_unembed": None,
                                   "train_mlp": None, "train_attn": None, "optimizer_config": ADAMW}
            sid = await h.create_session()
            h.store.add_model(sid, MA, 0, "fake/a", "a")
            h.store.add_model(sid, MB, 1, "fake/b", "b")
            found = (await h.post_json("/api/v1/sessions/search", {"session_id": sid})).json()
            assert found["sessions"][0]["checkpoints_count"] == 2
            assert t.a.requests == [] and t.b.requests == []
    run(main())


def test_a_checkpoint_op_on_a_down_engine_is_503_and_a_model_op_404(tmp_path):
    """Catches a final 404 for a checkpoint that is on disk, and a retried 503 for a model that went with its engine."""
    async def main():
        async with _two(tmp_path) as (t, h, a, b):
            sid = await h.create_session()
            path = f"tinker://{MB}/weights/wb"
            create = {"session_id": sid, "model_seq_id": 0, "path": path, "optimizer": False}
            for state in ("down", "not registered", "none registered"):
                if state == "down":
                    t.down("b")
                else:
                    gone = "b" if state == "not registered" else "a"
                    assert (await h.control.delete(f"/engines/{gone}", params={"socket": t.sock[gone]})).status_code == 204
                base = f"/api/v1/training_runs/{MB}/checkpoints"
                got = {
                    "delete": await h.sdk.delete(f"{base}/weights/wb", headers={"X-API-Key": API_KEY}),
                    "bare delete": await h.sdk.delete(f"{base}/wb?checkpoint_type=training", headers={"X-API-Key": API_KEY}),
                    "ttl": await h.sdk.put(f"{base}/weights/wb/ttl", headers={"X-API-Key": API_KEY}, json={"ttl_seconds": 60}),
                    "create via load": await h.post_json("/api/v1/load_weights", create),
                    "load into a model": await h.post_json("/api/v1/load_weights", {"model_id": MB, "path": path, "optimizer": False}),
                    "optim_step": await h.post_json("/api/v1/optim_step", {"model_id": MB}),
                    "sampler": await h.post_json("/api/v1/create_sampling_session",
                                                 {"session_id": sid, "sampling_session_seq_id": 0, "model_path": path}),
                }
                of_checkpoint = ("delete", "bare delete", "ttl", "create via load")
                of_model = 503 if state == "none registered" else 404   # an engine that is up may be about to register again
                assert {k: r.status_code for k, r in got.items()} == {
                    **dict.fromkeys(of_checkpoint, 503),
                    **dict.fromkeys(("load into a model", "optim_step", "sampler"), of_model)}, state
                assert all("'b'" in r.json()["error"] and MB in r.json()["error"] for k, r in got.items()
                           if k in of_checkpoint or of_model == 404), state
            assert t.b.requests == [] and h.store.model_ids() == []
    run(main())


def test_every_spelling_of_a_read_is_answered_by_the_gateway(tmp_path):
    """Catches `/checkpoints/` or `training%5Fruns` passing the gateway's route and reaching an engine, which 404s it."""
    async def main():
        async with _two(tmp_path) as (t, h, a, b):
            for path in [*READS, f"/api/v1/training_runs/{MB}", f"/api/v1/training_runs/{MB}/checkpoints"]:
                for spelled in (path + "/", path + "%2F", path.replace("_", "%5F")):
                    r = await h.get(spelled)
                    assert r.status_code == 200 and r.json() == (await h.get(path)).json(), (spelled, r.text)
            assert t.a.requests == [] and t.b.requests == []
    run(main())


def test_errors_keep_the_engines_shape(tmp_path):
    async def main():
        async with _two(tmp_path) as (t, h, a, b):
            for path, status in [("/api/v1/training_runs/nope", 404), ("/api/v1/training_runs/nope/checkpoints", 404),
                                 ("/api/v1/training_runs?project_id=other", 404), ("/api/v1/training_runs?limit=0", 422),
                                 (f"/api/v1/training_runs?offset={2 ** 63}", 422),
                                 (f"/api/v1/training_runs?limit=1000&offset={2 ** 63 - 1}", 422)]:
                assert (await h.get(path)).status_code == status, path
            for uri, status in [("/tmp/x", 400), ("tinker://nope/weights/w", 404), (f"tinker://{MA}/weights/nope", 404)]:
                r = await h.post_json("/api/v1/weights_info", {"tinker_path": uri})
                assert r.status_code == status and set(r.json()) == {"error", "status_code", "path"}, (uri, r.text)
            r = await h.sdk.post("/api/v1/weights_info", headers={"X-API-Key": API_KEY, "content-type": "application/json"},
                                 content=b'{"tinker_path": NaN}')
            assert r.status_code == 422, r.text
    run(main())


def test_a_download_url_opens_at_any_worker_with_the_deployments_key_and_not_with_another(tmp_path):
    async def main():
        a = Written(tmp_path, "a")
        await a.run(MA, "2026-01-01T00:00:00")
        await a.save(MA, "hf", CheckpointKind.EXTERNAL_WEIGHTS, size=3)
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        other = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        try:
            r = await h.get(f"/api/v1/training_runs/{MA}/checkpoints/external_weights/hf/external_weights_urls")
            [url] = r.json()["urls"].values()
            assert url.startswith("http://gateway/api/v1/external_weights/")
            assert (await other.sdk.get(url)).content == b"xxx"
            assert (await other.sdk.get(url[:-1] + ("0" if url[-1] != "0" else "1"))).status_code == 404
        finally:
            await h.close()
            await other.close()
        with pytest.raises(ValueError, match="signing key"):
            build_faces(config().replace(("external_weights", "url_signing_key"), ""), Registry())
    run(main())


def test_a_completed_export_whose_files_are_missing_is_500_not_an_empty_list(tmp_path):
    """Catches a gateway whose TINKERCLOUD_CHECKPOINT_BASE is not the engines' answering 200 with no URL."""
    async def main():
        a = Written(tmp_path, "a")
        await a.run(MA, "2026-01-01T00:00:00")
        await a.save(MA, "hf", CheckpointKind.EXTERNAL_WEIGHTS)
        (tmp_path / "bytes").rename(tmp_path / "elsewhere")
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        try:
            r = await h.get(f"/api/v1/training_runs/{MA}/checkpoints/external_weights/hf/external_weights_urls")
            assert r.status_code == 500 and "files are missing" in r.json()["error"], r.text
        finally:
            await h.close()
    run(main())


@pytest.mark.parametrize("where", ["engines/old", "."])
def test_records_that_come_to_wait_after_a_first_answer_are_not_left_out_of_the_lists(tmp_path, where):
    """An earlier release's directory put back beside a gateway that runs. Catches "nothing waits" remembered for good."""
    async def main():
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        try:
            assert (await h.get("/api/v1/training_runs")).status_code == 200
            (tmp_path / "meta" / where / "training_runs").mkdir(parents=True)
            for path in READS:
                assert (await h.get(path)).status_code == 503, path
        finally:
            await h.close()
    run(main())


def test_a_read_looks_for_waiting_records_off_the_event_loop(tmp_path, monkeypatch):
    """Every read looks. Catches METADATA_DIR on a slow volume stalling every other request of the worker."""
    seen, look = [], json_records._has_records

    def recorded(directory):
        seen.append(threading.current_thread())
        return look(directory)

    monkeypatch.setattr(json_records, "_has_records", recorded)

    async def main():
        async with _two(tmp_path) as (t, h, a, b):
            seen.clear()
            assert (await h.get("/api/v1/training_runs")).status_code == 200
            assert seen and threading.current_thread() not in seen
    run(main())


def test_an_earlier_releases_records_are_503_until_taken_over_and_then_listed(tmp_path):
    """Catches an upgraded gateway that starts before its engine and lists nothing with 200."""
    async def main():
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        try:
            runs = tmp_path / "meta" / "training_runs"
            runs.mkdir(parents=True)
            (runs / f"{MA}.json").write_text(json.dumps({
                "training_run_id": MA, "base_model": "fake/a", "created_at": "2026-01-01T00:00:00", "is_lora": True, "lora_rank": 2,
                "last_request_time": "2026-01-01T00:00:00", "model_owner": "o", "corrupted": False}))
            for path in READS:
                assert (await h.get(path)).status_code == 503, path
            engine = tmp_path / "meta" / "engines" / "gone"
            engine.mkdir(parents=True)
            runs.rename(engine / "training_runs")
            assert (await h.get("/api/v1/training_runs")).status_code == 503
            config = StorageConfig(**storage(tmp_path))
            await take_over_retired(Records(os.environ["TINKERCLOUD_STATE_URL"]), config, "fake", ONE_ENGINE)
            assert len((await h.get("/api/v1/training_runs")).json()["training_runs"]) == 1
        finally:
            await h.close()
    run(main())


def test_reads_are_503_while_the_state_server_is_down_and_work_again_once_it_is_back(tmp_path, own_state_server):
    url, stop, start = own_state_server

    async def main():
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path, state_url=url))
        try:
            assert (await h.get(READS[0])).status_code == 200
            await asyncio.to_thread(stop)
            for path in READS:
                r = await h.get(path)
                assert r.status_code == 503 and "sock" not in r.text, r.text
            await asyncio.to_thread(start)
            for _ in range(50):
                r = await h.get(READS[0])
                if r.status_code == 200:
                    break
                await asyncio.sleep(0.1)
            assert r.status_code == 200, r.text
        finally:
            await h.close()
    run(main())


def test_reads_beside_a_writer_never_fail_or_show_half_a_checkpoint(tmp_path):
    """Catches the file list of a checkpoint being overwritten or deleted answered as a whole one."""
    files = {f"{i}.bin" for i in range(40)}

    async def write(a, stop):
        while not stop.is_set():
            t = await a.store.begin_save(MA, CheckpointKind.EXTERNAL_WEIGHTS, "hf", options=SAVE, optimizer_config=ADAMW)
            for f in files:
                (t.root / f).write_bytes(b"x")
                await asyncio.sleep(0)
            await a.store.complete(t)
            await asyncio.sleep(0.002)
            await a.store.delete(t.ref)
            await a.store.remove_dropped()

    async def main():
        a, stop = Written(tmp_path, "a"), asyncio.Event()
        await a.run(MA, "2026-01-01T00:00:00")
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path))
        writer = asyncio.create_task(write(a, stop))
        seen = []
        try:
            for _ in range(300):
                for path in [*READS, f"/api/v1/training_runs/{MA}/checkpoints"]:
                    r = await h.get(path)
                    assert r.status_code == 200, (path, r.text)
                r = await h.get(f"/api/v1/training_runs/{MA}/checkpoints/external_weights/hf/external_weights_urls")
                seen.append(r.status_code)
                assert r.status_code != 200 or set(r.json()["urls"]) == files
        finally:
            stop.set()
            await writer
            await h.close()
        assert 200 in seen and set(seen) <= {200, 404, 425}, set(seen)
    run(main())


def test_a_gateway_that_starts_while_the_state_server_is_down_serves_what_needs_no_record(tmp_path, own_state_server):
    """Catches a replaced worker that exits before it serves, which stops the workers that do."""
    url, stop, start = own_state_server

    async def main():
        await asyncio.to_thread(stop)
        h = Harness(str(tmp_path), engines=ONE_ENGINE, storage=storage(tmp_path, state_url=url))
        try:
            assert (await h.get(READS[0])).status_code == 503
            refused = await h.post_json("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"})
            assert refused.status_code == 503, refused.text
            await asyncio.to_thread(start)
            assert (await h.get(READS[0])).status_code == 200
        finally:
            await h.close()
    run(main())
