"""Serving the gateway: one uvicorn server per listener, both in one event loop over one `Gateway`.

The SDK face is served on the TCP socket and the control face on the unix control socket, so the control routes
do not exist on TCP. With N workers, `supervise` spawns N processes that each run both servers over the sockets the
parent bound. A worker that dies after it began serving is replaced; a worker that dies before, or more than
`DEATHS_CAP` deaths within `DEATHS_WINDOW_S`, stops every worker and the parent with status 1.
"""
import asyncio
import collections
import ctypes
import multiprocessing
from multiprocessing.process import BaseProcess
import os
import select
import signal
import socket
import sqlite3
import sys
import threading
import time
from multiprocessing.connection import Connection, wait
from typing import Callable, Dict, Optional, Sequence, Tuple

from ..config import TrainingConfig, set_config
from .app import Faces, GatewayRefused, build_faces, open_shared
from .forward import engine_pool
from .registry import RegistryUnavailable
from .signal_free_server import SignalFreeServer, on_stop_signals, signal_free_server

# systemd's DefaultStartLimitBurst and DefaultStartLimitIntervalSec: more deaths than this in the window
# is a fault a restart repeats, handed to whatever runs the gateway
DEATHS_CAP = 5
DEATHS_WINDOW_S = 10.0
STOP_GRACE_S = 5.0   # the stop to SIGKILL for a worker that does not stop
_PR_SET_PDEATHSIG = 1   # <linux/prctl.h>


class GatewayServers:
    """The two faces' servers over their `Gateway`, which `run` starts before them and stops after both."""

    def __init__(self, faces: Faces, config: TrainingConfig) -> None:
        self.gateway = faces.gateway
        self.servers: Tuple[SignalFreeServer, SignalFreeServer] = (signal_free_server(faces.sdk, config, "off"),
                                                         signal_free_server(faces.control, config, "off"))

    def stop(self) -> None:
        """Ask both servers to stop once their open requests finish. Called again, it changes nothing."""
        for server in self.servers:
            server.should_exit = True

    def force(self) -> None:
        """Stop both servers now, dropping open requests."""
        for server in self.servers:
            server.should_exit = True
            server.force_exit = True

    async def run(self, sdk: socket.socket, control: socket.socket, serving: Optional[Callable[[], None]] = None) -> None:
        """Serve until both servers stop; one that stops stops the other. `serving` is called once both accept.
        A server that never started raises once both have stopped."""
        try:
            await self.gateway.start()
            tasks = [asyncio.create_task(self.servers[0].serve(sockets=[sdk])),
                     asyncio.create_task(self.servers[1].serve(sockets=[control]))]
            while not all(server.started for server in self.servers) and not any(task.done() for task in tasks):
                await asyncio.sleep(0.05)
            if serving is not None and all(server.started for server in self.servers):
                serving()
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            self.stop()
            # both drained before the gateway under them stops, even when one raised
            for result in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(result, BaseException):
                    raise result
            if not all(server.started for server in self.servers):
                raise RuntimeError("a gateway listener did not start; its log says why")
        finally:
            await self.gateway.stop()
            self.gateway.store.close()
            self.gateway.registry.close()


async def serve(config: TrainingConfig, sdk: socket.socket, control: socket.socket,
                serving: Optional[Callable[[], None]] = None, supervisor: Optional[Connection] = None) -> None:
    """One gateway worker until SIGTERM or SIGINT, or until `supervisor` (a pipe's read end) reads EOF: the
    supervisor's stop is not a signal, so it never counts as the second signal that forces."""
    servers = GatewayServers(build_faces(config), config)
    on_stop_signals(servers.stop, servers.force)
    if supervisor is not None:
        loop = asyncio.get_running_loop()

        def supervisor_stopped() -> None:
            loop.remove_reader(supervisor.fileno())
            servers.stop()
        loop.add_reader(supervisor.fileno(), supervisor_stopped)
    await servers.run(sdk, control, serving)


def _die_with_parent(parent: int) -> None:
    """SIGTERM this worker when the supervisor dies, so a SIGKILLed supervisor leaves no worker serving."""
    if sys.platform == "darwin":
        _die_with_parent_darwin(parent)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
    if os.getppid() != parent:   # it died before the prctl
        sys.exit(1)


def _die_with_parent_darwin(parent: int) -> None:
    """macOS has no PR_SET_PDEATHSIG. NOTE_EXIT fires when `parent` exits, SIGKILL included."""
    kq = select.kqueue()
    event = select.kevent(parent, filter=select.KQ_FILTER_PROC,
                          flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE, fflags=select.KQ_NOTE_EXIT)
    try:
        kq.control([event], 0)
    except OSError:
        if os.getppid() != parent:
            sys.exit(1)
        raise
    if os.getppid() != parent:   # it died before the kevent was registered
        sys.exit(1)

    def watch() -> None:
        kq.control(None, 1)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="parent-death", daemon=True).start()


def run_worker(config: TrainingConfig, sdk: socket.socket, control: socket.socket, serving, parent: int,
               supervisor: Connection) -> None:
    """A spawned worker's entry: the parent's configuration, CLI overrides included, its two sockets, the
    event it sets once both servers accept, and the pipe whose EOF stops it."""
    _die_with_parent(parent)
    set_config(config)

    def now_serving() -> None:
        serving.set()
        print(f"gateway: worker {os.getpid()} serving", file=sys.stderr, flush=True)
    asyncio.run(serve(config, sdk, control, now_serving, supervisor))


def preflight(config: TrainingConfig) -> None:
    """What every worker checks and opens at start, done once in the parent: a fault here exits before any worker
    is spawned, with a message naming the engine pool that does not fit or the directory."""
    try:
        engine_pool(config.gateway)
    except ValueError as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        sys.exit(1)
    try:
        registry, store = open_shared(config)
    except GatewayRefused as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        sys.exit(1)
    except (OSError, sqlite3.Error, RegistryUnavailable) as exc:
        print(f"gateway: cannot open the shared files under {config.storage.metadata_dir}: {exc}", file=sys.stderr)
        sys.exit(1)
    store.close()
    registry.close()


def supervise(config: TrainingConfig, sdk: socket.socket, control: socket.socket) -> int:
    """`config.gateway.workers` spawned workers over the bound sockets until SIGTERM or SIGINT (status 0) or a
    fault a replacement would repeat (status 1); see the module docstring."""
    preflight(config)
    ctx = multiprocessing.get_context("spawn")
    workers: Dict[int, Tuple[BaseProcess, object]] = {}
    deaths: collections.deque = collections.deque()
    # the workers' stop: they hold only the read end, so closing the write end (or the parent's death) is EOF
    stop_reader, stop_writer = ctx.Pipe(duplex=False)
    # a signal only wakes the loop below; raised from the handler it could land between a worker's start and
    # its record, and that worker would never be stopped
    woken, wake = os.pipe()

    def spawn() -> None:
        serving = ctx.Event()
        process = ctx.Process(target=run_worker, args=(config, sdk, control, serving, os.getpid(), stop_reader),
                              name="gateway-worker")
        process.start()
        workers[process.sentinel] = (process, serving)

    def on_signal(signum, frame) -> None:
        os.write(wake, b"\0")

    previous = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for _ in range(config.gateway.workers):
            spawn()
        while True:
            ready = wait([woken, *workers])
            if woken in ready:
                return 0
            for sentinel in ready:
                process, serving = workers.pop(sentinel)
                process.join()
                if not serving.is_set():
                    print(f"gateway: worker {process.pid} exited {process.exitcode} before it served; stopping",
                          file=sys.stderr)
                    return 1
                now = time.monotonic()
                deaths.append(now)
                while now - deaths[0] > DEATHS_WINDOW_S:
                    deaths.popleft()
                if len(deaths) > DEATHS_CAP:
                    print(f"gateway: {len(deaths)} workers died within {DEATHS_WINDOW_S:.0f} s; stopping", file=sys.stderr)
                    return 1
                print(f"gateway: worker {process.pid} died (exit {process.exitcode}); replacing it", file=sys.stderr)
                spawn()
    finally:
        stop_writer.close()
        _stop_all([process for process, _ in workers.values()])
        stop_reader.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(woken)
        os.close(wake)


def _stop_all(processes: Sequence[BaseProcess]) -> None:
    """Wait out the workers the closed stop pipe drains, then kill the ones still running."""
    deadline = time.monotonic() + STOP_GRACE_S
    for process in processes:
        process.join(max(deadline - time.monotonic(), 0))
    for process in processes:
        if process.is_alive():
            print(f"gateway: worker {process.pid} still runs {STOP_GRACE_S:.0f} s after the stop; killing it", file=sys.stderr)
            process.kill()
            process.join()
