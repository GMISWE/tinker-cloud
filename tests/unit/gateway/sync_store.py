"""The session store for tests that call it between requests: each call runs to its end, also inside a running event loop."""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from training.state.connection import StateConnection
from training.state.sessions import Sampler, SessionStore as AsyncStore


def finished(coro):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def raw(*command):
    return finished(StateConnection(os.environ["TINKERCLOUD_STATE_URL"]).command(*command))


def age(seconds, *workers):
    """Make each of `workers` have called last `seconds` ago, while the state server was heard all the time."""
    raw(b"HSET", b"reaper", b"hears_since", b"0")
    for worker in workers:
        raw(b"ZINCRBY", b"workers", str(-seconds).encode(), worker.encode())


class SessionStore:
    def __init__(self, _path=None):
        self.real = AsyncStore(os.environ["TINKERCLOUD_STATE_URL"])
        self.requests = {}
        self.claims = {}
        finished(self.real.begin())

    def __getattr__(self, name):
        return lambda *a, **k: finished(getattr(self.real, name)(*a, **k))

    def add_model(self, session_id, model_id, seq, base_model, engine, create_hash=None):
        request = self.real.new_create_request()
        self.requests.setdefault(model_id, []).append(request)
        return finished(self.real.add_model(session_id, model_id, seq, base_model, engine, create_hash, request))

    def settle_model(self, model_id, outcome):
        name = {True: "accepted", False: "refused", None: "unanswered"}.get(outcome, outcome)
        finished(self.real.settle_model(model_id, self.requests[model_id].pop(), name))

    def claim_expired(self, timeout_s, lease_s=600.0):
        claims = finished(self.real.claim_expired(timeout_s, lease_s))
        self.claims.update({m: claims.claim for _, models in claims.models for m in models})
        return claims.models

    def retry_reap(self, model_id):
        finished(self.real.release_claim(model_id, self.claims.pop(model_id, "none")))

    def remove_model(self, model_id):
        finished(self.real.remove_model(model_id, finished(self.real.last_request(model_id)), True))

    def add_sampler(self, *fields):
        sampler = Sampler(*fields)
        finished(self.real.add_sampler(sampler))
        return sampler

    def model_ids(self):
        keys = finished(self.real._state.command(b"KEYS", b"model:*"))
        return sorted(k.decode()[len("model:{"):-1] for k in keys)

    def close(self):
        pass
