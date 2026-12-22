"""The extension against a real server; each test has its own (`scripts/lib/state_server.sh`)."""
import asyncio
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest
from tinkercloud_state_client import StateClient, StateRefused, StateUnavailable


STATE_SERVER = str(Path(__file__).resolve().parents[2] / "scripts/lib/state_server.sh")


class Server:
    def __init__(self) -> None:
        self.directory = tempfile.mkdtemp(prefix="tcstate", dir="/tmp")   # a unix socket's path is short
        self.start()

    def start(self) -> None:
        self.url = subprocess.run([STATE_SERVER, "start", self.directory], check=True, stdout=subprocess.PIPE,
                                  text=True).stdout.strip()

    def stop(self) -> None:
        subprocess.run([STATE_SERVER, "stop", self.directory], check=True)


@pytest.fixture
def server():
    s = Server()
    yield s
    s.stop()
    shutil.rmtree(s.directory)


def test_replies_keep_their_types(server):
    async def main():
        state = StateClient(server.url)
        assert await state.execute_command(b"SET", b"k", b"\x00\xff") == "OK"
        assert await state.execute_command(b"GET", b"k") == b"\x00\xff"
        assert await state.execute_command(b"GET", b"absent") is None
        assert await state.execute_command(b"RPUSH", b"l", b"a", b"b") == 2
        assert await state.execute_command(b"LRANGE", b"l", b"0", b"-1") == [b"a", b"b"]
        assert await state.execute_script("return {KEYS[1], ARGV[1], 3}", [b"x"], [b"y"]) == [b"x", b"y", 3]
    asyncio.run(main())


def test_no_server_is_unavailable_at_once(tmp_path):
    start = time.monotonic()
    with pytest.raises(StateUnavailable):
        StateClient(f"redis+unix://{tmp_path}/none")
    assert time.monotonic() - start < 5


def test_a_callers_mistake_is_not_an_outage(server):
    """Catches a misspelled URL or an empty command reported as a server that is down, which a caller would retry."""
    for url in ("/data/state/valkey.sock", "redis+unx:///s"):
        with pytest.raises(ValueError, match="did not parse"):
            StateClient(url)
    for setting in ("db=1", "protocol=resp3"):
        with pytest.raises(ValueError, match="names a database or a protocol"):
            StateClient(f"{server.url}?{setting}")

    async def main():
        with pytest.raises(ValueError, match="empty command"):
            await StateClient(server.url).execute_command()
    asyncio.run(main())


def test_a_command_the_server_never_answers_holds_up_no_later_one(server):
    """Catches a call that times out, or whose caller gave up earlier, and leaves its connection to the calls after
    it, which then all time out."""
    async def waited_out():
        state = StateClient(server.url)
        held = state.execute_command(b"BLPOP", b"empty", b"0")
        await asyncio.sleep(0.5)   # calls in flight together reach the server in any order
        for call in (state.execute_command(b"ECHO", b"behind it"), held):
            with pytest.raises(StateUnavailable):
                await call
        assert await asyncio.wait_for(state.execute_command(b"ECHO", b"after"), 2) == b"after"

    async def given_up():
        state = StateClient(server.url)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(state.execute_command(b"BLPOP", b"empty", b"0"), 1)
        deadline = time.monotonic() + 13
        while True:
            try:
                assert await asyncio.wait_for(state.execute_command(b"ECHO", b"after"), 1) == b"after"
                return
            except asyncio.TimeoutError:
                assert time.monotonic() < deadline, "the connection was never replaced"

    async def main():
        await asyncio.gather(waited_out(), given_up())
    asyncio.run(main())


def test_a_refused_login_is_tried_again(server):
    """Catches a StateClient that keeps the answer to one failed login for the life of the process."""
    async def main():
        await StateClient(server.url).execute_command(b"CONFIG", b"SET", b"requirepass", b"pw")
        state = StateClient(server.url + "?pass=pw")
        server.stop()
        server.start()   # it holds no password now, and refuses a login that names one
        with pytest.raises(StateRefused):
            while True:   # the first call may only find the old connection broken
                try:
                    await state.execute_command(b"PING")
                except StateUnavailable:
                    continue
        await StateClient(server.url).execute_command(b"CONFIG", b"SET", b"requirepass", b"pw")
        assert await state.execute_command(b"PING") == "PONG"
        await state.execute_command(b"CONFIG", b"SET", b"requirepass", b"")
    asyncio.run(main())


def test_an_error_the_server_answers_is_refused_and_not_unavailable(server):
    """Catches a full server or a broken script reported as a server that is down, which a caller would retry."""
    async def main():
        state = StateClient(server.url)
        await state.execute_command(b"SET", b"k", b"v")
        with pytest.raises(StateRefused, match="WRONGTYPE"):
            await state.execute_command(b"LPUSH", b"k", b"x")
        with pytest.raises(StateRefused):
            await state.execute_script("return redis.call('LPUSH', KEYS[1], 'x')", [b"k"], [])
        await state.execute_command(b"CONFIG", b"SET", b"maxmemory", b"1")
        with pytest.raises(StateRefused, match="OOM"):
            await state.execute_command(b"SET", b"k2", b"v")
        assert await state.execute_command(b"GET", b"k") == b"v"
    asyncio.run(main())


@pytest.mark.parametrize("reply", [b"-LOADING Valkey is loading the dataset in memory\r\n",
                                   b"-BUSY Valkey is busy running a script\r\n", b"HTTP/1.1 400 Bad Request\r\n"])
def test_a_reply_that_is_no_answer_is_unavailable(reply):
    """Catches a state that ends by itself (LOADING, BUSY) reported as a refusal, which a caller would not try again,
    and a reply outside the protocol reported as the caller's mistake. A stand-in answers: a real server is in
    these states only with a large data set or a script of seconds."""
    listener = socket.create_server(("127.0.0.1", 0))

    def answer(connection):
        with connection:
            while request := connection.recv(65536):   # each command is one array, `*<n>`
                connection.sendall(reply * request.count(b"*"))

    def serve():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:   # closed: the test is over
                return
            threading.Thread(target=answer, args=(connection,), daemon=True).start()
    threading.Thread(target=serve, daemon=True).start()
    with listener, pytest.raises(StateUnavailable):
        StateClient(f"redis://127.0.0.1:{listener.getsockname()[1]}")


def test_a_restarted_server_is_used_again_with_what_it_held(server):
    """Catches a client that stays broken after a restart, for commands and for scripts (the server forgot them)."""
    async def main():
        state = StateClient(server.url)
        await state.execute_script("return redis.call('SET', KEYS[1], ARGV[1])", [b"k"], [b"v"])
        server.stop()
        with pytest.raises(StateUnavailable):
            await asyncio.wait_for(state.execute_command(b"GET", b"k"), 10)
        server.start()

        async def until_answered(call):
            deadline = time.monotonic() + 10
            while True:
                try:
                    return await call()
                except StateUnavailable:
                    assert time.monotonic() < deadline, "still unavailable 10 s after the server came back"
                    await asyncio.sleep(0.05)
        assert await until_answered(lambda: state.execute_command(b"GET", b"k")) == b"v"
        get_script = "return redis.call('GET', KEYS[1])"
        assert await until_answered(lambda: state.execute_script(get_script, [b"k"], [])) == b"v"
    asyncio.run(main())


def test_a_cancelled_call_leaves_the_connection_in_step(server):
    """Catches a reply left on the connection by a cancelled call and handed to the next one."""
    async def main():
        state = StateClient(server.url)
        await state.execute_command(b"SET", b"big", b"x" * 5_000_000)
        for i in range(20):
            call = state.execute_command(b"GET", b"big")
            await asyncio.sleep(0)
            call.cancel()
            assert await state.execute_command(b"ECHO", b"%d" % i) == b"%d" % i
    asyncio.run(main())


def test_a_slow_call_holds_up_no_other_task_of_the_loop(server):
    """Catches a call that blocks the event loop while the server works."""
    async def main():
        state = StateClient(server.url)
        busy = state.execute_script("local t = redis.call('TIME') local e = t[1] * 1000 + t[2] / 1000 + 500 "
                            "repeat t = redis.call('TIME') until t[1] * 1000 + t[2] / 1000 > e return 1", [], [])
        ticks = 0
        while not busy.done():
            await asyncio.sleep(0.01)
            ticks += 1
        assert await busy == 1 and ticks > 10
    asyncio.run(main())
