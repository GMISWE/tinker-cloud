"""What a gateway worker keeps of the samplers."""
from typing import Dict, Optional

from ..state.sessions import Sampler, SessionStore


class SamplerCache:
    """Per-worker cache of samplers: a hit costs no I/O, a miss reads the state server once. An entry is
    right until its session is reaped, after which the engine answers 404 for the model, or until its engine's start
    ends: the reader then puts the record's new one."""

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
