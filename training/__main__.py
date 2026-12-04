"""TinkerCloud server entrypoint: `python -m training [--backend B] [--host H] [--port P]`.

One process serving today's deployments: the gateway on the TCP port and the engine, named after
its backend, on a unix socket under METADATA_DIR, registered with the gateway over a second
unix socket there. The split form is `python -m training.gateway` plus `python -m training.engine`.

Backend selection is explicit (Constitution P3): the flag, else TINKERCLOUD_BACKEND,
else the config default. Everything else comes from the environment via
`training.config.TrainingConfig` and the per-backend config models under
`training/backends/<backend>/config.py`.
"""
import argparse
import asyncio
import os
import sys

from .backends.factory import SUPPORTED_BACKENDS
from .config import CONTROL_SOCKET_ENV, TrainingConfig, get_config, set_config
from .engine.__main__ import serve as serve_engine
from .gateway.app import build_faces
from .gateway.serve import GatewayServers, preflight
from .gateway.sockets import SocketBusy, bind_engine_socket, bind_tcp_socket, bind_unix_socket
from .storage.engine_dir import EngineDir, EngineDirRefused


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training", description="TinkerCloud training API")
    parser.add_argument("--backend", choices=list(SUPPORTED_BACKENDS), default=None,
                        help="training backend (default: TINKERCLOUD_BACKEND, else miles)")
    parser.add_argument("--host", default=None, help="bind host (default: TRAINING_HOST or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="bind port (default: TRAINING_PORT or 8000)")
    args = parser.parse_args(argv)

    config = get_config()
    if args.backend:
        config.backend.backend_type = args.backend
    if args.host:
        config.server.host = args.host
    if args.port:
        config.server.port = args.port
    metadata_dir = config.storage.metadata_dir
    metadata_dir.mkdir(parents=True, exist_ok=True)
    config.engine.name = config.engine.name or config.backend.backend_type
    config.gateway.control_socket = os.path.abspath(os.getenv(CONTROL_SOCKET_ENV) or str(metadata_dir / "control.sock"))
    config.engine.control_socket = config.gateway.control_socket
    if config.gateway.workers != 1:   # one process, one worker: a count meant for `python -m training.gateway` is a mistake here
        raise ValueError(f"the single process runs one gateway worker; TINKERCLOUD_GATEWAY_WORKERS={config.gateway.workers} is not honoured")
    set_config(config)

    try:
        own = EngineDir(config.storage, config.engine.name, config.one_engine())
        control = bind_unix_socket(config.gateway.control_socket)
        engine_socket = bind_engine_socket(str(metadata_dir.resolve()), config.engine.name)
    except (EngineDirRefused, SocketBusy) as exc:
        print(f"training: {exc}", file=sys.stderr)
        sys.exit(1)
    config.engine.socket = engine_socket.getsockname()
    sdk = bind_tcp_socket(config.server.host, config.server.port)
    preflight(config)   # a refusal of the shared files exits here with a message, as the gateway's does
    try:
        asyncio.run(serve_single(config, sdk, control, engine_socket))
    finally:
        own.close()


async def serve_single(config: TrainingConfig, sdk, control, engine_socket) -> None:
    """The gateway and the engine in one event loop; a signal stops the engine first (it unregisters),
    then the gateway's two servers."""
    gateway = GatewayServers(build_faces(config), config)
    serving = asyncio.create_task(gateway.run(sdk, control))
    try:
        await serve_engine(config, engine_socket, also_stop=gateway)
    finally:
        gateway.stop()
        await serving


if __name__ == "__main__":
    main()
