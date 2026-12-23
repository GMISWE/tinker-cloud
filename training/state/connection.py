"""One connection to the state server, shared by the tasks of a process that use it."""
import asyncio
from typing import Any, Awaitable, Callable, Optional, Sequence

from tinkercloud_state_client import StateClient, StateUnavailable


class StateConnection:
    """Raises the client's StateUnavailable and StateRefused; a write that raised StateUnavailable may have happened."""

    def __init__(self, state_url: Optional[str]) -> None:
        if state_url is None:   # the entry points refuse this first, with how to start one (require_state)
            raise ValueError("a state server is needed: TINKERCLOUD_STATE_URL is unset")
        self._url = state_url
        self._client: Optional[StateClient] = None

    async def _connected(self) -> StateClient:
        """Connects at the first call: a process that starts while the server is away serves what needs no state."""
        if self._client is None:
            self._client = await asyncio.to_thread(StateClient, self._url)   # it waits for an answer
        return self._client

    async def script(self, source: str, keys: Sequence[bytes], args: Sequence[str]) -> Any:
        """EVAL with the source, not EVALSHA: a server whose memory is full refuses to load a script it has not run since its
        start, also one that only reads or deletes, and accepts this."""
        return await self.command(b"EVAL", source.encode(), str(len(keys)).encode(), *keys, *(a.encode() for a in args))

    async def command(self, *args: bytes) -> Any:
        return await self._sent(lambda client: client.execute_command(*args))

    async def _sent(self, send: Callable[[StateClient], Awaitable[Any]]) -> Any:
        """Once more when the first got no answer: after a restart of the server, the first call on the old connection
        fails. The first may have been carried out, so each call leaves the same state when it is made twice."""
        client = await self._connected()
        try:
            return await send(client)
        except StateUnavailable:
            return await send(client)
