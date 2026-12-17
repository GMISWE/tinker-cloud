"""Listening sockets the gateway and the engines bind themselves, so a stale path is handled before uvicorn sees it."""
import errno
import glob
import os
import socket
import subprocess
import sys
import uuid

# The listen backlog each engine socket asks for; the kernel holds no more than `listen_limit()` of it.
ENGINE_BACKLOG = 4096


class SocketBusy(RuntimeError):
    """Another process accepts on the path."""


def listen_limit() -> int:
    """The most pending connections this host's kernel queues on one listening socket, read live: `listen()` takes
    no more, whatever it asks for. Not `socket.SOMAXCONN`, the C header's value when Python was built."""
    if sys.platform == "linux":
        with open("/proc/sys/net/core/somaxconn") as f:
            return int(f.read())
    if sys.platform == "darwin":
        return int(subprocess.run(["/usr/sbin/sysctl", "-n", "kern.ipc.somaxconn"],
                                  capture_output=True, text=True, check=True).stdout)
    raise RuntimeError(f"no socket queue limit is known for platform {sys.platform!r}")


def refuses(path: str) -> bool:
    """True when nothing listens on `path`: the file is gone, or a connect is refused. A listener whose
    backlog is full (the connect would block) is listening; a non-blocking connect never waits.
    That is Linux (EAGAIN). On macOS a connect past a full backlog is refused (ECONNREFUSED) like a dead
    listener's, so the gateway's pool stays below an engine's backlog (`forward.engine_pool`) and a refusal
    still means nothing listens."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.setblocking(False)
    try:
        probe.connect(path)
    except (ConnectionRefusedError, FileNotFoundError):
        return True
    except BlockingIOError:   # EAGAIN: the backlog is full, the listener is alive
        return False
    finally:
        probe.close()
    return False


def bind_engine_socket(directory: str, name: str, backlog: int = ENGINE_BACKLOG) -> socket.socket:
    """Bind a fresh `<directory>/<name>.<hex>.sock` for this start of engine `name`, after removing the
    name's earlier socket files that nothing listens on. Each start has its own path, so the gateway can
    tell a refused connect on an earlier start from this one (its registration names this path)."""
    for old in glob.glob(os.path.join(glob.escape(directory), f"{glob.escape(name)}.*.sock")):
        if refuses(old):
            os.unlink(old)
    return bind_unix_socket(os.path.join(directory, f"{name}.{uuid.uuid4().hex[:12]}.sock"), backlog)


def bind_unix_socket(path: str, backlog: int = 4096) -> socket.socket:
    """Bind and listen on `path`. A stale file (nothing accepts) is replaced; a live listener raises SocketBusy,
    as does a process that binds the path between the check and our bind.
    Owner-only: whoever can connect can register an engine or call one. Call it before the process starts
    threads: the umask is process-wide while `bind` runs."""
    if os.path.exists(path):
        if not refuses(path):
            raise SocketBusy(f"another process listens on {path}")
        os.unlink(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    umask = os.umask(0o177)   # bind creates the file 0600: a chmod after it leaves a window under the process umask
    try:
        sock.bind(path)
    except OSError as exc:
        sock.close()
        if exc.errno == errno.EADDRINUSE:
            raise SocketBusy(f"another process bound {path}") from exc
        if exc.errno == errno.ENAMETOOLONG or "path too long" in str(exc):
            # macOS sun_path holds 103 bytes. Linux holds 107. A pytest tmp path exceeds the Mac limit.
            raise OSError(exc.errno, f"unix socket path is {len(os.fsencode(path))} bytes and this host refuses it: {path}") from exc
        raise
    finally:
        os.umask(umask)
    sock.listen(backlog)
    return sock


def bind_tcp_socket(host: str, port: int, backlog: int = 4096) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(backlog)
    return sock
