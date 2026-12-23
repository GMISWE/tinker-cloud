"""The engine's registration client against the gateway's control face: register, heartbeat on the interval, re-register, unregister."""
import asyncio
import os

import httpx
import pytest

from training.config import AuthConfig, EngineConfig, EngineEntry, EnginesTable
from training.engine import register
from training.engine.register import RegisterClient
from training.gateway.app import build_faces, control_face
from training.gateway.registry import Registry

from ..gateway.support import API_KEY, config, run, serve_uds

INTERVAL = 0.05
ONE_ENGINE = EnginesTable(entries=[EngineEntry(name="fake", backend="fake")])


def _client(gw_sock: str, gpus, key: str = "k") -> RegisterClient:
    engine = EngineConfig(name="fake", socket="/tmp/fake.sock", control_socket=gw_sock, gpus=gpus, heartbeat_interval_s=INTERVAL)
    return RegisterClient(engine, AuthConfig(api_key=key), "fake")


def test_heartbeats_keep_the_row_fresh_and_close_unregisters(tmp_path):
    async def main():
        registry = Registry()
        gw_sock = str(tmp_path / "gw.sock")
        async with serve_uds(control_face(registry, ONE_ENGINE), gw_sock):
            client = _client(gw_sock, [0])
            client.start(base_model_sampling=False, supported_models=[])
            await asyncio.wait_for(client.registered.wait(), 5)
            row = registry.get("fake")
            assert row is not None and row.pid == os.getpid() and row.gpus == [0]
            for _ in range(6):
                await asyncio.sleep(INTERVAL)
                async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=gw_sock), base_url="http://g") as c:
                    rows = (await c.get("/engines")).json()["engines"]
                assert len(rows) == 1 and rows[0]["heartbeat_age_s"] < 2 * INTERVAL, rows
            await client.close()
            assert registry.rows() == []
            await client.close()   # idempotent
    run(main())


def test_a_gateway_that_lost_the_row_gets_it_back_on_the_next_heartbeat(tmp_path):
    async def main():
        registry = Registry()
        gw_sock = str(tmp_path / "gw.sock")
        async with serve_uds(control_face(registry, ONE_ENGINE), gw_sock):
            client = _client(gw_sock, [])
            client.start(base_model_sampling=False, supported_models=[])
            await asyncio.wait_for(client.registered.wait(), 5)
            registry.unregister("fake", "/tmp/fake.sock")
            deadline = asyncio.get_running_loop().time() + 2
            while registry.get("fake") is None and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(INTERVAL)
            assert registry.get("fake") is not None
            await client.close()
    run(main())


def test_a_refused_registration_is_not_retried(tmp_path):
    async def main():
        registry = Registry()
        registry.register("other", "fake", None, "/tmp/other.sock", 1, False, [])
        gw_sock = str(tmp_path / "gw.sock")
        only_other = EnginesTable(entries=[EngineEntry(name="other", backend="fake")])   # "fake" is not in the table
        async with serve_uds(control_face(registry, only_other), gw_sock):
            client = _client(gw_sock, None)
            client.start(base_model_sampling=False, supported_models=[])
            await asyncio.wait_for(client.refused.wait(), 5)
            await asyncio.sleep(0.3)
            assert not client.registered.is_set() and registry.get("fake") is None
            assert registry.get("other") is not None
            await client.close()
            assert registry.get("other") is not None   # close() of a refused client deletes nothing
    run(main())


def test_registration_waits_for_a_gateway_that_is_not_up_yet(tmp_path):
    async def main():
        registry = Registry()
        gw_sock = str(tmp_path / "gw.sock")
        client = _client(gw_sock, [])
        client.start(base_model_sampling=False, supported_models=[])
        await asyncio.sleep(0.3)
        assert not client.registered.is_set()
        async with serve_uds(control_face(registry, ONE_ENGINE), gw_sock):
            await asyncio.wait_for(client.registered.wait(), 10)
            assert registry.get("fake") is not None
            await client.close()
    run(main())


def test_registration_carries_the_api_key_the_engines_listener_takes(tmp_path):
    async def main():
        registry = Registry()
        faces = build_faces(config(), registry)
        gw_sock = str(tmp_path / "gw.sock")
        async with serve_uds(faces.control, gw_sock):
            wrong = _client(gw_sock, [], key="not-the-key")
            wrong.start(base_model_sampling=False, supported_models=[])
            await asyncio.wait_for(wrong.refused.wait(), 5)   # a 401 is a refusal, not retried
            assert registry.get("fake") is None
            await wrong.close()
            client = _client(gw_sock, [], key=f"zz-other-key, {API_KEY}")   # listed second, sent: it sorts first
            client.start(base_model_sampling=False, supported_models=[])
            await asyncio.wait_for(client.registered.wait(), 5)
            await client.close()
            assert registry.rows() == []
        await faces.sdk.state.gateway.stop()
    run(main())


def test_a_report_the_gateway_cannot_record_now_is_sent_again(tmp_path, monkeypatch):
    """Catches a save that fails for good, its weights written, because the state server restarted meanwhile, and a
    failed create whose row then holds its model_seq_id."""
    async def main():
        client = _client(str(tmp_path / "gw.sock"), [])
        answers, asked = [503, httpx.ConnectError("no gateway"), 200, 404], []

        def answer(request):
            asked.append(request.url.path)
            next_one = answers.pop(0)
            if isinstance(next_one, Exception):
                raise next_one
            return httpx.Response(next_one)
        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://gateway")
        await client.sampler_created("s", "m", 1, "p", "b")
        assert asked == ["/engines/fake/samplers"] * 3
        with pytest.raises(httpx.HTTPStatusError):   # its session is gone: asking again changes nothing
            await client.sampler_created("s", "m", 1, "p", "b")
        assert len(asked) == 4
        failed = "/engines/fake/models/m"
        for reports in ([503, 503, 204], [404]):   # until it is taken; there is no such row
            answers += reports
            del asked[:]
            await asyncio.wait_for(client.model_failed("m"), 0.5)   # the client waits for the create's error behind it
            if client._owed:
                await asyncio.wait(client._owed, timeout=5)
            assert asked == [failed] * len(reports) and answers == []
        monkeypatch.setattr(register, "GATEWAY_RETRY_S", 1.0)
        answers += [503] * 10
        await client.model_failed("m")
        await asyncio.wait(client._owed, timeout=8)
        assert not client._owed and answers   # it gave up: a report hours late could drop a newer model of the id
        await client._client.aclose()
    run(main())
