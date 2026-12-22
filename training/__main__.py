"""TinkerCloud server entrypoint: `python -m training [--backend B] [--host H] [--port P]`.

One process serving today's deployments: the gateway on the TCP port and the engine, named after
its backend, on a unix socket under METADATA_DIR, registered with the gateway over a second
unix socket there. The split form is `python -m training.gateway` plus `python -m training.engine`.

Every setting comes from `training.config.load_config`: its flag, else its environment variable, else its
default (Constitution P3).
"""
import argparse
import asyncio
import os
import sys

from .config import TrainingConfig, load_config, set_config
from .engine.__main__ import serve as serve_engine
from .gateway.app import build_faces
from .gateway.serve import GatewayServers, preflight
from .gateway.sockets import SocketBusy, bind_engine_socket, bind_tcp_socket, bind_unix_socket
from .state import require_state
from .storage.engine_dir import EngineDir, EngineDirRefused


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training", description="TinkerCloud training API")
    config, _ = load_config(parser, ["backend", "server"], argv)
    require_state(config.storage, "training")
    metadata_dir = config.storage.metadata_dir
    metadata_dir.mkdir(parents=True, exist_ok=True)
    name = config.engine.name or config.backend.backend_type   # the single process's engine: its backend's name
    config = config.replace(("engine", "name"), name)
    # one socket for both halves: TINKERCLOUD_CONTROL_SOCKET (the gateway's field), else one beside the metadata
    control_path = config.gateway.control_socket if config.gateway.source_of("control_socket") != "default" \
        else str(metadata_dir / "control.sock")
    control_path = os.path.abspath(control_path)
    config = config.replace(("gateway", "control_socket"), control_path).replace(("engine", "control_socket"), control_path)
    if config.gateway.workers != 1:   # one process, one worker: a count meant for `python -m training.gateway` is a mistake here
        raise ValueError(f"the single process runs one gateway worker; TINKERCLOUD_GATEWAY_WORKERS={config.gateway.workers} is not honoured")

    try:
        own = EngineDir(config.storage, name, config.one_engine())
        control = bind_unix_socket(config.gateway.control_socket)
        engine_socket = bind_engine_socket(str(metadata_dir.resolve()), name)
    except (EngineDirRefused, SocketBusy) as exc:
        print(f"training: {exc}", file=sys.stderr)
        sys.exit(1)
    config = config.replace(("engine", "socket"), engine_socket.getsockname())
    set_config(config)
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
