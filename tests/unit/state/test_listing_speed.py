"""A list over ten thousand checkpoints, of many runs or of one, leaves the gateway's event loop to its other requests."""
import asyncio
import os
import time

import httpx
from fastapi import FastAPI

from tinkercloud.training.checkpoints.kinds import CheckpointKind
from tinkercloud.training.checkpoints.store import CheckpointRef
from tinkercloud.training.checkpoints.store import entry_text
from tinkercloud.training.config import ExternalWeightsConfig, StorageConfig
from tinkercloud.training.gateway.record_routes import add_record_routes
from tinkercloud.training.gateway.records import DurableRecords
from tinkercloud.training.models.requests import CheckpointSearchRequest

HELD_LIMIT_S = 0.050   # read: 0.007 to 0.021 with the records parsed in a thread, about 0.09 on the loop
MODELS, PER_MODEL = 1000, 10


def _record(model_id, i):
    now = f"2026-01-01T00:00:00.{i:06d}"
    return {"model_id": model_id, "kind": "weights", "name": f"step_{i}", "status": "completed", "step": i, "ephemeral": False,
            "weight_version": i, "error": None, "completed_at": now, "created_at": now, "expires_at": None,
            "user_metadata": {"k": "v" * 50}, "optimizer_config": {"type": "adamw"}, "size_bytes": 5,
            "dir": f"saves/{i:032x}/step_{i}"}


def test_no_list_holds_the_event_loop(records, tmp_path):
    ids = [f"model_fake_{m:016x}" for m in range(MODELS)]
    runs = {m: {"base_model": "b", "created_at": "2026-01-01T00:00:00", "is_lora": True, "lora_rank": 2} for m in ids}
    entries = {m: {CheckpointRef.make(m, CheckpointKind.WEIGHTS, f"step_{i}").record_key: entry_text(_record(m, i), None)
                   for i in range(PER_MODEL)} for m in ids}
    served = DurableRecords(StorageConfig(state_url=os.environ["TINKERCLOUD_STATE_URL"], metadata_dir=tmp_path / "meta",
                                          checkpoint_base=tmp_path / "ckpt"))
    big = f"model_fake_{MODELS:016x}"
    runs[big] = {**runs[ids[0]], "last_request_time": "2026-01-01T00:00:00",
                 "training_run_id": big}
    of_one = {CheckpointRef.make(big, CheckpointKind.WEIGHTS, f"step_{i}").record_key: entry_text(_record(big, i), None)
              for i in range(MODELS * PER_MODEL)}
    gaps = []

    async def tick():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    async def held(read):
        """The longest hold of the loop over a read, the median of 5: a pause of the machine is not the read's."""
        longest = []
        for _ in range(5):
            gaps.clear()
            await read()
            await asyncio.sleep(0)
            longest.append(max(gaps))
        return sorted(longest)[2]

    async def main():
        await records.take_over("e", runs, entries, {m: PER_MODEL for m in ids})
        page, total = await served.checkpoints(100, 0)
        assert (len(page), total) == (100, MODELS * PER_MODEL)
        ticker = asyncio.create_task(tick())
        got = {"list": await held(lambda: served.checkpoints(100, 0)), "usage": await held(served.usage),
               "search": await held(lambda: served.search(CheckpointSearchRequest(base_models=["b"], limit=100)))}
        await records.take_over("e2", {big: runs[big]}, {big: of_one}, {})
        app = FastAPI()
        add_record_routes(app, served, ExternalWeightsConfig(url_signing_key="k"))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway")
        path = f"/api/v1/training_runs/{big}/checkpoints"
        assert len((await client.get(path)).json()["checkpoints"]) == MODELS * PER_MODEL
        got["one run's"] = await held(lambda: client.get(path))
        got["the run"] = await held(lambda: client.get(f"/api/v1/training_runs/{big}"))
        ticker.cancel()
        print({name: f"{1000 * s:.0f} ms" for name, s in got.items()})
        assert max(got.values()) < HELD_LIMIT_S, got
    asyncio.run(main())
