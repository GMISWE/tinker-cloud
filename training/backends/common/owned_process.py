"""A server process, with every process it starts, that lives no longer than the process that started it.

A signal to the server alone is not enough: vLLM's engine process, which holds the GPU, is a child of the server and
outlives a SIGKILL of it. So the server gets a session of its own, and that whole process group is stopped: SIGTERM, and
SIGKILL if any of it still runs `grace_s` later. The owner's `stop()` does it, and when the owner dies, by SIGKILL too, a
watchdog does: the owner holds the only write end of a pipe, which the watchdog reads to its end.

The watchdog is no child of the owner: a Ray worker kills its children when it exits. This file is also the watchdog's
script, run by path and isolated: it imports the standard library only.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, List, Optional

# SIGKILL ends a process at once, unless it waits in a driver.
KILLED_WITHIN_S = 30.0


def _runs(group: int) -> bool:
    """Whether a process of `group` runs. A zombie does not (a container's first process may never reap it), unless it has
    threads left: its main thread has ended, and another, in a driver call perhaps, still holds what the process held."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_bytes().rsplit(b")", 1)[1].split()   # the name before them may hold any byte
        except (FileNotFoundError, ProcessLookupError):   # it exited since the glob
            continue
        state, pgrp, threads = fields[0], int(fields[2]), int(fields[17])   # proc(5): fields 3, 5 and 20
        if pgrp == group and (state not in (b"Z", b"X") or threads > 1):
            return True
    return False


def _stop_group(group: int, grace_s: float) -> None:
    for signum, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, KILLED_WITHIN_S)):
        if not _runs(group):
            return
        try:
            os.killpg(group, signum)
        except ProcessLookupError:   # the last of it exited since
            return
        deadline = time.monotonic() + wait_s
        while _runs(group) and time.monotonic() < deadline:
            time.sleep(0.1)


class OwnedProcess:
    """`args` running, its output in `log`. Linux only."""

    def __init__(self, args: List[str], log: IO[bytes], grace_s: float = 30.0):
        self._grace_s = grace_s
        lifeline_read, lifeline = os.pipe()
        self._lifeline: Optional[int] = lifeline
        try:
            # it returns once the watchdog runs on its own
            subprocess.run([sys.executable, "-I", "-S", __file__, str(lifeline_read), str(grace_s)], pass_fds=(lifeline_read,),
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, check=True)
            # the server's own process names itself to the watchdog, before it runs `args`: no owner has to live for that,
            # and where it fails nothing was started
            self._proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                                          preexec_fn=lambda: os.write(lifeline, f"{os.getpid()}\n".encode()))
        except BaseException:
            os.close(lifeline)
            raise
        finally:
            os.close(lifeline_read)

    def poll(self) -> Optional[int]:
        """The server's exit code; None while it runs."""
        return self._proc.poll()

    def stop(self) -> None:
        """Returns when nothing of the server runs; raises if some of it survives SIGKILL. Safe to call twice."""
        if self._lifeline is None:
            return
        _stop_group(self._proc.pid, self._grace_s)
        if _runs(self._proc.pid):   # the watchdog stays: it tries again when this process ends
            raise RuntimeError(f"process group {self._proc.pid} still runs {KILLED_WITHIN_S:.0f} s after SIGKILL")
        self._proc.wait()
        os.close(self._lifeline)
        self._lifeline = None


def _watch(lifeline: int, grace_s: float) -> None:
    if os.fork():
        return   # the owner waits for this process; the watchdog is the child, which is now nobody's
    with os.fdopen(lifeline) as owner:
        group = owner.readline()
        owner.read()
    if group:   # empty: no server was started
        _stop_group(int(group), grace_s)


if __name__ == "__main__":
    _watch(int(sys.argv[1]), float(sys.argv[2]))
