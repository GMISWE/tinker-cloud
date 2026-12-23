"""/health is the gateway's own: 200 with or without engines; the model list is the UP engines',
each engine is listed UP or DOWN, and an engine that does not answer is named within 2 s."""
import asyncio
import time

from .support import Harness, run, serve_uds


def test_health_reports_the_engines_models_and_the_registry(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        try:
            r = await h.sdk.get("/health")
            assert r.status_code == 200 and r.json()["engines"] == [], r.text
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                h.engine.model_ids = ["model_fake_0000000000000001", "model_fake_0000000000000002"]
                h.store.add_model(await h.create_session(), "model_fake_0000000000000009", 0, "fake/tiny", "fake")   # in the registry, not on the engine
                for path in ("/health", "/api/v1/health"):
                    assert (await h.sdk.get(path)).json()["model_ids"] is None   # a keyless probe sees no live model ids
                    r = await h.sdk.get(path, headers={"X-API-Key": h.cfg.auth.api_key})
                    assert r.status_code == 200, r.text
                    doc = r.json()
                    assert doc["status"] == "healthy" and doc["model_ids"] == h.engine.model_ids and doc["active_training_clients"] == 2
                    assert doc["engines"] == [{"name": "fake", "state": "UP"}]
            # the engine's socket is gone but its registration is still there: DOWN, the gateway still healthy
            t0 = time.monotonic()
            r = await h.sdk.get("/health")
            assert r.status_code == 200 and time.monotonic() - t0 < 2.0
            assert r.json()["engines"] == [{"name": "fake", "state": "DOWN"}], r.text
        finally:
            await h.close()
    run(main())


def test_an_engine_that_accepts_and_never_answers_is_named_within_two_seconds(tmp_path):
    async def main():
        h = Harness(str(tmp_path))
        hung = []

        async def never(reader, writer):
            hung.append(writer)
            await asyncio.Event().wait()

        server = await asyncio.start_unix_server(never, path=h.engine_socket)
        try:
            await h.register()
            t0 = time.monotonic()
            r = await h.sdk.get("/health")
            took = time.monotonic() - t0
            assert r.status_code == 200 and took < 2.0, (r.text, took)
            [entry] = r.json()["engines"]
            assert entry["state"] == "UP" and entry["error"].startswith("engine fake unreachable"), r.text
        finally:
            for w in hung:
                w.close()
            server.close()
            await server.wait_closed()
            await h.close()
    run(main())
