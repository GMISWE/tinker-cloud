"""What a gateway worker keeps of the samplers."""
from typing import Dict, Optional

from ..state.sessions import Sampler, SessionStore


class SamplerCache:
    """Per-worker routing hints: a hit costs no I/O, a miss reads the state server once.
    Entries may outlive a reaped session, so metadata readers must use the state store.
    When a loaded model's engine start ends, the router puts the rebound record."""

    def __init__(self, store: SessionStore, max_entries: int = 65536) -> None:
        self._store = store
        self._max = max_entries
        self._cache: Dict[str, Sampler] = {}

    async def lookup(self, sampler_id: str) -> Optional[Sampler]:
        sampler = self._cache.get(sampler_id)
        if sampler is None:   # the miss: one store read, cached when found (the warm path reads nothing)
            sampler = await self._store.load_sampler(sampler_id)
            if sampler is not None:
                self.put(sampler)
        return sampler

    def put(self, sampler: Sampler) -> None:
        if len(self._cache) >= self._max:
            self._cache.clear()
        self._cache[sampler.sampler_id] = sampler
