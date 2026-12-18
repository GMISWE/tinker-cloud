"""`bind_unix_socket` when its own bind fails: the caller's umask comes back, and a path another process
bound between the stale check and the bind is SocketBusy, the error every caller handles. `listen_limit` reads the
host's own setting for the socket queue on each platform it knows, and refuses any other."""
import errno
import io
import os
import socket
import subprocess
import sys

import pytest

from training.gateway import sockets
from training.gateway.sockets import SocketBusy, bind_unix_socket


class _FailingBind(socket.socket):
    error = errno.EACCES

    def bind(self, address):
        raise OSError(self.error, os.strerror(self.error))


@pytest.mark.parametrize("error, raised", [(errno.EACCES, PermissionError), (errno.EADDRINUSE, SocketBusy)])
def test_a_failed_bind_restores_the_umask_and_names_a_busy_path(tmp_path, monkeypatch, error, raised):
    """Catches the umask restored only after a bind that succeeded (it would stay 0177 for the process),
    and EADDRINUSE escaping as a bare OSError, which the entry points do not catch."""
    monkeypatch.setattr(_FailingBind, "error", error)
    monkeypatch.setattr(socket, "socket", _FailingBind)
    caller_umask = os.umask(0o022)
    try:
        with pytest.raises(raised):
            bind_unix_socket(str(tmp_path / "s.sock"))
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(caller_umask)


def test_a_path_the_host_refuses_as_too_long_names_its_length():
    path = "/tmp/" + ("n" * 200)
    with pytest.raises(OSError, match=f"{len(path)} bytes") as raised:
        bind_unix_socket(path)
    assert path in str(raised.value)


@pytest.mark.parametrize("platform, queued", [("linux", 1000), ("darwin", 200)])
def test_the_socket_queue_limit_is_the_hosts_setting_not_pythons_build_constant(monkeypatch, platform, queued):
    """Catches `listen_limit()` answering `socket.SOMAXCONN`, the C header's value when Python was built, in place
    of the host's net.core.somaxconn or kern.ipc.somaxconn. The two agree in CI's Linux image (4096) and on a Mac at
    128, so every other test passes with it; on a host whose setting was lowered, the gateway's pool would outgrow
    the engine socket's queue again."""
    def proc(path):
        assert path == "/proc/sys/net/core/somaxconn"
        return io.StringIO(f"{queued}\n")

    def sysctl(argv, **kwargs):
        assert argv == ["/usr/sbin/sysctl", "-n", "kern.ipc.somaxconn"]
        return subprocess.CompletedProcess(argv, 0, stdout=f"{queued}\n")

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sockets, "open", proc, raising=False)
    monkeypatch.setattr(subprocess, "run", sysctl)
    assert sockets.listen_limit() == queued


def test_a_platform_with_no_known_socket_queue_limit_is_refused(monkeypatch):
    """Catches a fallback queue size for a platform the gateway cannot read one on: a guess above the host's real
    queue is the bug of a pool the engine socket cannot hold."""
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(RuntimeError, match=r"^no socket queue limit is known for platform 'win32'$"):
        sockets.listen_limit()
