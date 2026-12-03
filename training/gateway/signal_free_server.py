"""The uvicorn server the gateway and the engine serve their listeners with, and the signals that stop it."""
import asyncio
import contextlib
import signal
from typing import Callable

import uvicorn

from ..config import TrainingConfig

# a pooled connection can sit idle behind a deep queue; uvicorn's 5 s default would close it
KEEPALIVE_S = 300


class SignalFreeServer(uvicorn.Server):
    """A uvicorn server that leaves the process's signals alone. uvicorn's own `Server.capture_signals` replaces the
    SIGINT/SIGTERM handlers with `signal.signal` for the length of `serve()`, so of several servers in one process the
    last to start takes them, and re-raises a captured signal once `serve()` returns. Hypothesis, not observed: the
    re-raise can end the process before the code after `serve()` runs. Here the caller owns the signals
    (`on_stop_signals`) and sets `should_exit`."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


def signal_free_server(app, config: TrainingConfig, lifespan: str) -> SignalFreeServer:
    """`app` served with the process's log settings and `KEEPALIVE_S`. `lifespan` "on" runs the app's startup and
    shutdown (the engine's); "off" leaves them to the caller (the gateway's two faces share one)."""
    return SignalFreeServer(uvicorn.Config(app, lifespan=lifespan, log_level=config.server.log_level.lower(),
                                      access_log=config.server.access_log, timeout_keep_alive=KEEPALIVE_S))


def on_stop_signals(stop: Callable[[], None], force: Callable[[], None]) -> None:
    """SIGTERM and SIGINT on the running loop: the first calls `stop` (drain open requests), any later one `force`
    (drop them), as uvicorn does for a second Ctrl-C."""
    loop = asyncio.get_running_loop()
    signalled = []

    def handle() -> None:
        (force if signalled else stop)()
        signalled.append(True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, handle)
