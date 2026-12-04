"""The gateway process: `python -m training.gateway [--host H] [--port P] [--control-socket C] [--workers N] [--client aiohttp|httpx]`.

The parent binds the SDK's TCP port and the control socket engines register on. With one worker it serves them
itself; with N it spawns N workers and supervises them (`serve.py`).
"""
import argparse
import asyncio
import os
import sys

from ..config import get_config, set_config
from .serve import preflight, serve, supervise
from .sockets import SocketBusy, bind_tcp_socket, bind_unix_socket


def _positive(arg: str) -> int:
    value = int(arg)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{arg}: must be at least 1")
    return value


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.gateway", description="TinkerCloud gateway")
    parser.add_argument("--host", default=None, help="bind host (default: TRAINING_HOST or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="bind port (default: TRAINING_PORT or 8000)")
    parser.add_argument("--control-socket", default=None, help="unix socket engines register and report on (default: TINKERCLOUD_CONTROL_SOCKET)")
    parser.add_argument("--workers", type=_positive, default=None, help="worker processes (default: TINKERCLOUD_GATEWAY_WORKERS or 1)")
    parser.add_argument("--client", choices=["aiohttp", "httpx"], default=None, help="engine-facing HTTP client (httpx: the measurement baseline)")
    parser.add_argument("--pool", type=_positive, default=None, help="max connections to one engine, per worker")
    args = parser.parse_args(argv)

    try:
        config = get_config()
    except ValueError as exc:   # pydantic's ValidationError is one; the message names the field
        print(f"gateway: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.host is not None:
        config.server.host = args.host
    if args.port is not None:
        config.server.port = args.port
    if args.control_socket is not None:
        config.gateway.control_socket = args.control_socket
    config.gateway.control_socket = os.path.abspath(config.gateway.control_socket)   # the listener is told apart by its path
    if args.workers is not None:
        config.gateway.workers = args.workers
    if args.client is not None:
        config.gateway.client = args.client
    if args.pool is not None:
        config.gateway.pool_size = args.pool
    set_config(config)

    try:
        control = bind_unix_socket(config.gateway.control_socket)
    except SocketBusy as exc:
        print(f"gateway: {exc}", file=sys.stderr)
        sys.exit(1)
    sdk = bind_tcp_socket(config.server.host, config.server.port)
    if config.gateway.workers == 1:
        preflight(config)   # supervise() runs it for N workers
        asyncio.run(serve(config, sdk, control))
    else:
        sys.exit(supervise(config, sdk, control))


if __name__ == "__main__":
    main()
