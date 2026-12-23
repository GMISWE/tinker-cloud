"""How long one session search over many sessions keeps the gateway's event loop from its other requests."""
import asyncio
import multiprocessing
import time

from .support import Harness

HELD_LIMIT_S = 0.060   # read: 0.019 to 0.050, most of it one full garbage collection (0.020 to 0.036), of what the imports made


def _searches(directory, report):
    """Report (query, seconds it took, the longest hold of the loop) of each search."""
    async def main():
        h = Harness(directory)
        store, read = h.gateway.store, []
        for i in range(0, 10000, 100):
            await asyncio.gather(*(store.create_session([], {"i": str(i + j)}, "t", f"name {i + j}") for j in range(100)))
        try:
            for query in ({"limit": 20}, {"limit": 20, "display_name": "name 77"}, {"limit": 20, "user_metadata": {"i": "9"}}):
                held, done = 0.0, False

                async def watch():
                    nonlocal held
                    last = time.perf_counter()
                    while not done:
                        await asyncio.sleep(0)
                        now = time.perf_counter()
                        held, last = max(held, now - last), now
                watcher = asyncio.create_task(watch())
                t = time.perf_counter()
                r = await h.post_json("/api/v1/sessions/search", query)
                took = time.perf_counter() - t
                done = True
                await watcher
                assert r.status_code == 200 and r.json()["sessions"], r.text
                read.append((query, took, held))
        finally:
            await h.close()
        return read
    report.put(asyncio.run(main()))


def test_a_search_over_ten_thousand_sessions_leaves_the_loop_to_others(tmp_path, capsys):
    """Catches sessions read or parsed in one piece on the loop: every other request waits for the whole search. In a process
    of its own: a garbage collection also walks what the tests before it left, 0.045 to 0.096 s after this directory's."""
    spawn = multiprocessing.get_context("spawn")
    report = spawn.Queue()
    own = spawn.Process(target=_searches, args=(str(tmp_path), report))
    own.start()
    try:
        read = report.get(timeout=60)
    finally:
        own.kill()
        own.join()
    with capsys.disabled():
        for query, took, held in read:
            print(f"{query}: {took:.2f} s, loop held {held * 1000:.1f} ms at most")
    assert len(read) == 3 and max(held for _, _, held in read) < HELD_LIMIT_S, read
