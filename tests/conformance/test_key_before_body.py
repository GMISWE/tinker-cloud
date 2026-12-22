"""A live server holds nothing of the body of a request without a valid key."""
import os
import socket
import time

import pytest

MB = 1 << 20
SENT_MB = 256
HELD_LIMIT_MB = 32


def _resident_mb(pid: int) -> float:
    """The process and its children: a gateway with workers serves from the processes it spawned."""
    with open(f"/proc/{pid}/statm") as f:
        own = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / MB
    children = []
    for thread in os.listdir(f"/proc/{pid}/task"):
        with open(f"/proc/{pid}/task/{thread}/children") as f:
            children += f.read().split()
    return own + sum(_resident_mb(int(child)) for child in children)


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="reads resident memory from Linux /proc")
@pytest.mark.parametrize("key", ["", "wrong"])
@pytest.mark.parametrize("path", ["/api/v1/forward_backward", "/api/v1/create_session", "/api/v1/sessions/search"])
def test_a_body_sent_without_a_valid_key_is_not_held(server, path, key):
    """Catches a read of the body ahead of the key check that only the served stack shows (a middleware, a server
    setting): the gateway then holds as much as the caller sends."""
    key_line = f"X-API-Key: {key}\r\n" if key else ""
    with socket.create_connection(("127.0.0.1", server.port), timeout=20) as s:
        before = _resident_mb(server.proc.pid)
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: gateway\r\n{key_line}Content-Type: application/json\r\n"
                  "Transfer-Encoding: chunked\r\n\r\n".encode())
        chunk = b"%x\r\n" % MB + b" " * MB + b"\r\n"
        for _ in range(SENT_MB):
            s.sendall(chunk)
        time.sleep(0.3)   # the last chunks are in the socket's buffers, not yet read
        held = _resident_mb(server.proc.pid) - before   # read before the body ends: nothing has been freed by an answer
        s.sendall(b"0\r\n\r\n")
        assert s.recv(4096).startswith(b"HTTP/1.1 401 ")
    assert held < HELD_LIMIT_MB, f"{held:.0f} MB held of {SENT_MB} MB sent"
