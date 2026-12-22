"""The gateway process: `python -m training.gateway [--host H] [--port P] [--control-socket C] [--workers N] [--client aiohttp|httpx]`.

The parent binds the SDK's TCP port and the control socket engines register on. With one worker it serves them
itself; with N it spawns N workers and supervises them (`serve.py`).
"""
import argparse
import asyncio
import os
import sys

from ..config import load_config, set_config
from ..state import require_state
from .serve import preflight, serve, supervise
from .sockets import SocketBusy, bind_tcp_socket, bind_unix_socket


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.gateway", description="TinkerCloud gateway")
    config, _ = load_config(parser, ["server", "gateway"], argv)
    # the listener is told apart by its path
    config = config.replace(("gateway", "control_socket"), os.path.abspath(config.gateway.control_socket))
    set_config(config)
    require_state(config.storage, "gateway")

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
