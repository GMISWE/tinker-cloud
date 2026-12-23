"""Engine shutdown ends within its limit while an operation never returns.

Catches: shutdown awaiting a held pass with no limit. The model's free queues behind the pass and
backend.close() waits for it, so the process never reaches the Ray shutdown; every other test passes,
because none holds a pass across shutdown. And a free left running once the limit ends: it would reach
the backend after the process tore it down."""
import asyncio
import contextlib
import logging
import os

import pytest

from tinkercloud.training import api
from tinkercloud.training.api import create_app
from tinkercloud.training.config import TrainingConfig
from tinkercloud.training.gateway.reaper import ModelReaper
from tests.datums import ce_datum

LIMIT_S = 0.5
SLACK_S = 2.0   # a bound on the rest of shutdown; not measured


def _config(tmp_path) -> TrainingConfig:
    return TrainingConfig.from_env(
        {"backend": {"backend_type": "fake"}, "engine": {"shutdown_timeout_s": LIMIT_S},
         "external_weights": {"url_signing_key": "k"}},
        environ={"METADATA_DIR": str(tmp_path / "meta"), "TINKERCLOUD_CHECKPOINT_BASE": str(tmp_path / "ckpt"),
                 "TINKERCLOUD_STATE_URL": os.environ["TINKERCLOUD_STATE_URL"]})


@contextlib.contextmanager
def _api_log(caplog):
    """Startup's logging.basicConfig(force=True) drops pytest's handler from the root logger."""
    logger = logging.getLogger(api.__name__)
    logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)


def _held(config, phase: str) -> str:
    return (f"Shutdown: {phase} did not end within {LIMIT_S:g} s, the limit TINKERCLOUD_SHUTDOWN_TIMEOUT_S sets "
            f"({config.engine.source_of('shutdown_timeout_s')}); exiting, models still held: ")


def test_shutdown_ends_within_its_limit_while_a_pass_is_held(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_BACKEND_GATE", str(tmp_path))
    (tmp_path / "m.fb.hold").touch()
    config = _config(tmp_path)
    app = create_app(config)

    held = []

    async def serve_then_shut_down():
        loop = asyncio.get_running_loop()
        async with app.router.lifespan_context(app):
            backend = app.state.backend
            h = await backend.create_model("m", "r", "fake/tiny", 0, optimizer="adamw")
            app.state.runtime.training_clients["m"] = {"backend_handle": h}   # the reaper frees it at shutdown
            held.append(asyncio.ensure_future(backend.forward_backward(h, [ce_datum([1, 2])], "cross_entropy")))
            await asyncio.sleep(0)        # the pass is submitted
            while h.scheduler.queued():   # the worker has taken it, and the gate holds it
                await asyncio.sleep(0.005)
            start = loop.time()
        return loop.time() - start

    async def main():
        try:   # a shutdown without the limit never ends: fail on the bound instead of hanging the suite
            return await asyncio.wait_for(serve_then_shut_down(), LIMIT_S + SLACK_S)
        finally:
            for task in held:
                task.cancel()

    with _api_log(caplog):
        elapsed = asyncio.run(main())
    assert elapsed < LIMIT_S + SLACK_S, elapsed
    assert _held(config, "freeing the models") + "['m']" in caplog.text


def test_a_backend_close_that_outlives_its_cancel_does_not_hold_shutdown(tmp_path, monkeypatch, caplog):
    """Catches the limit cancelling the backend's close and waiting for it to end: a close awaiting work that
    outlives a cancel (verl's sampler build waits for its thread) would hold shutdown past the limit."""
    config = _config(tmp_path)
    app = create_app(config)

    async def main():
        released = asyncio.Event()

        async def close():
            while not released.is_set():
                try:
                    await released.wait()
                except asyncio.CancelledError:
                    continue   # the work goes on whatever the caller cancels
        loop = asyncio.get_running_loop()
        # the close ends at the bound whatever happens, so a handler that waits for it fails instead of hanging
        loop.call_later(LIMIT_S + SLACK_S, released.set)
        async with app.router.lifespan_context(app):
            monkeypatch.setattr(app.state.backend, "close", close)
            start = loop.time()
        return loop.time() - start

    with _api_log(caplog):
        elapsed = asyncio.run(main())
    assert elapsed < LIMIT_S + SLACK_S, elapsed
    assert _held(config, "closing the backend") + "[]" in caplog.text


def test_a_timeout_a_free_raises_is_not_taken_for_the_limit(tmp_path, monkeypatch, caplog):
    """Catches every TimeoutError read as the limit running out: a free's own timeout (Ray's GetTimeoutError is
    one) would be logged as the limit, its traceback lost; and Ray and the futures store stay open after it."""
    config = _config(tmp_path)
    app = create_app(config)

    async def shutdown(model_ids, reason="shutdown"):
        raise TimeoutError("a free's own timeout")

    closed = []

    async def main():
        async with app.router.lifespan_context(app):
            monkeypatch.setattr(app.state.model_reaper, "shutdown", shutdown)
            monkeypatch.setattr(app.state.futures_storage, "close", lambda: closed.append(True))

    with _api_log(caplog), pytest.raises(TimeoutError, match="a free's own timeout"):
        asyncio.run(main())
    assert "did not end within" not in caplog.text
    assert closed == [True]



def test_a_reaper_shutdown_that_is_cancelled_cancels_its_frees():
    """Catches the frees left running when the engine's limit cancels the reaper: they would reach the backend
    after Ray shut down."""
    ended = []

    async def free(model_id, reason):
        try:
            await asyncio.Event().wait()   # a free that never returns
        except asyncio.CancelledError:
            ended.append(model_id)
            raise

    async def main():
        reaper = ModelReaper(free)
        shutdown = asyncio.ensure_future(reaper.shutdown(["a", "b"]))
        await asyncio.sleep(0.05)
        shutdown.cancel()
        await asyncio.gather(shutdown, return_exceptions=True)
        return sorted(ended)

    assert asyncio.run(main()) == ["a", "b"]


@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_limit_that_would_end_shutdown_before_it_starts_is_refused(value):
    """Catches a limit of 0 or below accepted: shutdown would abandon every model at once, with no free tried."""
    with pytest.raises(ValueError, match="shutdown_timeout_s"):
        TrainingConfig.from_env(environ={"TINKERCLOUD_SHUTDOWN_TIMEOUT_S": value})


def test_the_limit_is_read_from_its_variable():
    """Catches the field renamed with its variable left behind: a deployment's limit would be ignored."""
    config = TrainingConfig.from_env(environ={"TINKERCLOUD_SHUTDOWN_TIMEOUT_S": "7.5"})
    assert (config.engine.shutdown_timeout_s, config.engine.source_of("shutdown_timeout_s")) == (
        7.5, "env TINKERCLOUD_SHUTDOWN_TIMEOUT_S")
    assert TrainingConfig.from_env(environ={}).engine.shutdown_timeout_s == 20.0
