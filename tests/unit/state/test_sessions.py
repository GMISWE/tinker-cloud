"""Atomic sampler-create reservations and the session that owns their lifetime."""
import asyncio

import pytest

from tinkercloud.training.state.sessions import Sampler, SessionGone, SessionStore


def test_concurrent_sampler_creates_share_only_their_own_session_sequence(state_server):
    """Different workers race on two sequences; save-created samplers have no create sequence."""
    async def main():
        stores = [SessionStore(state_server) for _ in range(8)]
        sid = await stores[0].create_session([], {}, "t", None)
        saved = Sampler(f"{sid}_0_saved", sid, "m", "fake/tiny", None, None)
        await stores[0].add_sampler(saved)
        assert await stores[0].sampler_at_sequence(sid, 0) is None
        candidates = [Sampler(f"s{i}", sid, None, "fake/tiny", None, None) for i in range(8)]
        owners = await asyncio.gather(*(store.add_sampler(sampler, sequence=(i % 2, "hash"))
                                       for i, (store, sampler) in enumerate(zip(stores, candidates))))
        assert len(set(owners[::2])) == len(set(owners[1::2])) == 1
        assert owners[0] != owners[1]
        assert set((await stores[0].get_session(sid)).sampler_ids) == {saved.sampler_id, *owners}
        restarted = SessionStore(state_server)
        assert await restarted.sampler_at_sequence(sid, 0) == (owners[0], "hash")
        assert await restarted.sampler_at_sequence(sid, 1) == (owners[1], "hash")
        assert await restarted.sampler_at_sequence(sid, 2) is None
        assert await restarted.add_sampler(candidates[1], sequence=(0, "hash")) == owners[0]
        other = await restarted.create_session([], {}, "t", None)
        assert await restarted.add_sampler(Sampler("other", other, None, "fake/tiny", None, None),
                                           sequence=(0, "hash")) == "other"
    asyncio.run(main())


def test_sampler_create_reservations_end_only_when_the_session_is_erased(state_server):
    """Finish retains samplers; expiry removes their sequence keys and prevents resurrection."""
    async def main():
        store = SessionStore(state_server)
        sid = await store.create_session([], {}, "t", None)
        sampler = Sampler("first", sid, None, "fake/tiny", None, None)
        assert await store.add_sampler(sampler, sequence=(0, "hash")) == "first"
        assert await store._state.command(b"TTL", f"sampler_sequences:{{{sid}}}".encode()) == -1
        await store.finish(sid, "success", None)
        assert await store.load_sampler("first") == sampler
        assert await store.sampler_at_sequence(sid, 0) == ("first", "hash")
        assert await store.add_sampler(sampler, sequence=(0, "different")) is None
        await store.claim_expired(-1)
        assert await store.load_sampler("first") is None
        assert await store.sampler_at_sequence(sid, 0) is None
        assert await store._state.command(b"KEYS", b"*{" + sid.encode() + b"}*") == []
        with pytest.raises(SessionGone):
            await store.add_sampler(sampler, sequence=(0, "hash"))
    asyncio.run(main())
