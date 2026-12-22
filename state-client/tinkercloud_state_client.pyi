from asyncio import Future
from collections.abc import Sequence

Reply = None | int | bytes | str | list["Reply"]

class StateUnavailable(ConnectionError):
    """No answer: the server is down, still reading its data or busy with a long script, or the connection broke with the command's outcome unknown."""

class StateRefused(RuntimeError):
    """The server answered with an error: its memory is full, a script failed, a key has another type."""

class StateClient:
    """A connection every task of the process shares. A command that meets a broken connection, or gets no answer in
    10 s, raises StateUnavailable and is not sent again; the next one has a new connection. Calls in flight
    together reach the server in any order: await the first where the order matters. A command that waits
    in the server (BLPOP) holds up every other task's, and one that changes the connection (MULTI, SELECT, SUBSCRIBE, HELLO, CLIENT REPLY)
    changes it for them all: use neither here, and a script for what MULTI does. An error text that is not UTF-8
    (a script's own, or one that repeats a binary argument) breaks the connection: it arrives as StateUnavailable."""

    def __init__(self, url: str) -> None:
        """Connects and pings; StateUnavailable when no server answers there, ValueError for a
        URL that does not parse, or names a database other than 0 or RESP3."""
    def execute_command(self, *args: bytes) -> Future[Reply]:
        """Runs one command. Called on a running event loop, as `execute_script` is."""
    def execute_script(self, source: str, keys: Sequence[bytes], args: Sequence[bytes]) -> Future[Reply]:
        """Runs a Lua script; no other client's command runs between its first and its last."""
