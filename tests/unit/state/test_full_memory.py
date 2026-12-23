"""A state server whose memory is full, and that has run none of our scripts since its start."""
import asyncio

from tinkercloud.training.state.records import Records

from ..conftest import raw_command


def test_a_full_server_that_was_restarted_still_reads_and_deletes(own_state_server):
    """Catches a script the server has to load first: with its memory full it refuses to."""
    url, stop, start = own_state_server

    async def write():
        records = Records(url)
        await records.save_run("m", {"created_at": "2026-01-01T00:00:00"})
        assert await records.replace_entry("m", "weights--w", None, "{}", engine="e")

    async def read_and_delete():
        records = Records(url)
        await raw_command(url, b"CONFIG", b"SET", b"maxmemory", b"1")
        assert (await records.page_of_runs(10, 0))[1] == 1
        assert await records.replace_entry("m", "weights--w", "{}", None, engine="e")
    asyncio.run(write())
    stop()
    start()
    asyncio.run(read_and_delete())
