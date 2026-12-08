"""`bind_unix_socket` when its own bind fails: the caller's umask comes back, and a path another process
bound between the stale check and the bind is SocketBusy, the error every caller handles."""
import errno
import os
import socket

import pytest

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
