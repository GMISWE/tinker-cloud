"""One engine: `python -m training.engine --name N --backend B [--socket-dir D] [--control-socket C] [--num-gpus K]`.

The engine serves on its unix socket only, starts its own Ray head when the backend
needs Ray, and registers with the gateway once the socket accepts.
"""
import argparse
import asyncio
import os
import sys
from typing import TYPE_CHECKING, Optional

from ..api import create_app
from ..backends.factory import SUPPORTED_BACKENDS
from ..config import TrainingConfig, get_config, set_config
from ..gateway.signal_free_server import on_stop_signals, signal_free_server
from ..gateway.sockets import SocketBusy, bind_engine_socket
from ..storage.engine_dir import EngineDir, EngineDirRefused
from ..utils.helpers import valid_engine_name
from .register import RegisterClient

if TYPE_CHECKING:   # the single process passes its gateway; a lone engine imports none of it
    from ..gateway.serve import GatewayServers

SOCKET_DIR = "/run/tinkercloud"


def _gpus(arg: str) -> list:
    try:
        return [int(g) for g in arg.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--gpus {arg!r}: comma-separated integers") from exc


def _name(arg: str) -> str:
    try:
        return valid_engine_name(arg)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.engine", description="TinkerCloud engine")
    parser.add_argument("--name", required=True, type=_name,
                        help="engine name (lowercase letters, digits, underscores); every request and model id carries it")
    parser.add_argument("--backend", choices=list(SUPPORTED_BACKENDS), default=None,
                        help="training backend (default: TINKERCLOUD_BACKEND, else miles)")
    parser.add_argument("--socket-dir", default=SOCKET_DIR,
                        help=f"directory of the unix socket this start serves on, <name>.<random>.sock (default: {SOCKET_DIR})")
    parser.add_argument("--control-socket", default=None, help="the gateway's control socket to register with (default: TINKERCLOUD_CONTROL_SOCKET, else none)")
    parser.add_argument("--heartbeat-interval", type=float, default=None, help="seconds between heartbeats")
    parser.add_argument("--num-gpus", type=int, default=None, help="GPUs the in-process Ray head owns (default: Ray detects)")
    parser.add_argument("--gpus", type=_gpus, default=None,
                        help="GPU indices this engine states in its registration, e.g. 0,1,2,3 (default: not stated)")
    parser.add_argument("--ray-temp-dir", default=None, help="Ray temp dir (default: /tmp/ray-<name>)")
    args = parser.parse_args(argv)

    config = get_config()
    if args.backend:
        config.backend.backend_type = args.backend
    config.engine.name = args.name
    config.engine.control_socket = args.control_socket or config.engine.control_socket
    if args.heartbeat_interval is not None:
        config.engine.heartbeat_interval_s = args.heartbeat_interval
    config.engine.ray_local = True
    config.engine.num_gpus = args.num_gpus
    config.engine.gpus = args.gpus
    config.engine.ray_temp_dir = args.ray_temp_dir or f"/tmp/ray-{args.name}"
    set_config(config)

    try:
        own = EngineDir(config.storage, args.name, config.one_engine())   # before the socket: a refused start never registers
        sock = bind_engine_socket(os.path.abspath(args.socket_dir), args.name)
    except (EngineDirRefused, SocketBusy) as exc:
        print(f"engine {args.name}: {exc}", file=sys.stderr)
        sys.exit(1)
    config.engine.socket = sock.getsockname()
    try:
        asyncio.run(serve(config, sock))
    finally:
        own.close()


async def serve(config: TrainingConfig, sock, also_stop: Optional["GatewayServers"] = None) -> None:
    """Serve the engine until SIGTERM/SIGINT; then unregister, stop, and stop `also_stop` (a gateway sharing this
    process) after it. A second signal forces both."""
    name, socket_path = config.engine.name, config.engine.socket
    if name is None or socket_path is None:
        raise RuntimeError("an engine needs a name and a socket")
    app = create_app(config)
    register: Optional[RegisterClient] = None
    if config.engine.control_socket:
        register = RegisterClient(config.engine, config.auth, config.backend.backend_type)
    app.state.gateway_client = register   # the routers announce the samplers they mint through it
    server = signal_free_server(app, config, "on")
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    stopping = False

    async def stop() -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        if register is not None:
            await register.close()   # leave the gateway before the models go: no request lands on a dying engine
        server.should_exit = True

    loop = asyncio.get_running_loop()

    def force() -> None:
        server.should_exit = server.force_exit = True
        if also_stop is not None:
            also_stop.force()
    on_stop_signals(lambda: loop.create_task(stop()), force)
    while not server.started and not serving.done():
        await asyncio.sleep(0.05)
    if serving.done():      # startup failed, or a signal came first; serve() carries any error
        await serving
        return
    if register is not None and not stopping:   # the socket accepts: now the gateway may route to us
        register.start(app.state.backend.serves_base_model_sampling,
                       [m.model_dump() for m in config.supported_models])
    await serving
    if register is not None:
        await register.close()
    if also_stop is not None:
        also_stop.stop()


if __name__ == "__main__":
    main()
