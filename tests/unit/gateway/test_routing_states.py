"""Where a request about a run of engine b goes, one row for each engines table, kind of run id and state of b. A case of
its own per state let a fix for one state break another; a change here changes the cells it means to, and no others.

The other engines are all up or all away. `test_adopted_checkpoints.py` has the rest: one of them away on its own, a base
model no engine serves, and a run with no record."""
import asyncio
import re
from types import SimpleNamespace

import orjson
import pytest

from training.config import EngineEntry, EnginesTable
from training.gateway.app import build_faces
from training.gateway.decide import Reject
from training.gateway.records import Keeper
from training.gateway.registry import Registry
from training.gateway.sessions import SessionStore

from .support import config
from .test_decide import HEADERS


def _table(**base_models):
    return EnginesTable(entries=[EngineEntry(name=name, backend="fake", base_models=models) for name, models in base_models.items()])


TABLES = {"both": _table(a=["fake/a"], b=["fake/b"]), "b left": _table(a=["fake/a"], c=["fake/b"]), "only a": _table(a=None),
          "only b": _table(b=None), "none": None}

# run: its id names b; or it was made from a checkpoint, whose id names no engine, and the session store has its engine
#   (recorded) or lost it (unknown).
# b: up; away (DOWN, or not registered, while the others are up); crashed (DOWN, and no other is registered); nobody (no
#   engine is registered).
# kept by b / kept by a / no checkpoint: who the records say has the run's checkpoints; a once it took them over, which
#   needs b away ("-").
# delete: a checkpoint's DELETE. load: a load_weights that makes a model from it. model op: an optim_step.
# A cell is the engine the request goes to, or the refusal's status and the engine its message names.
ROWS = """
engines table | run      | b       | kept by b: delete, load | kept by a: delete, load | no checkpoint: delete, load | model op
both          | named    | up      | b      | b      | -      | -      | b      | b      | b
both          | named    | away    | 503 b  | 503 b  | a      | 503 b  | 404 b  | 404 b  | 404 b
both          | named    | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
both          | named    | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 503
both          | recorded | up      | b      | b      | -      | -      | b      | b      | b
both          | recorded | away    | 503 b  | 503 b  | a      | 503 b  | 404 b  | 404 b  | 404 b
both          | recorded | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
both          | recorded | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 503    | 503    | 503
both          | unknown  | up      | b      | b      | -      | -      | 404    | 404    | 404
both          | unknown  | away    | 503 b  | 503 b  | a      | 503 b  | 404    | 404    | 404
both          | unknown  | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404    | 404    | 404
both          | unknown  | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 404    | 404    | 404
b left        | named    | away    | 503 b  | 503 b  | a      | c      | 404 b  | 404 b  | 404 b
b left        | named    | crashed | 503 b  | 503 b  | 503 a  | 503 c  | 404 b  | 404 b  | 404 b
b left        | named    | nobody  | 503 b  | 503 b  | 503 a  | 503 c  | 404 b  | 404 b  | 503
b left        | recorded | away    | 503 b  | 503 b  | a      | c      | 404 b  | 404 b  | 404 b
b left        | recorded | crashed | 503 b  | 503 b  | 503 a  | 503 c  | 404 b  | 404 b  | 404 b
b left        | recorded | nobody  | 503 b  | 503 b  | 503 a  | 503 c  | 503    | 503    | 503
b left        | unknown  | away    | 503 b  | c      | a      | c      | 404    | 404    | 404
b left        | unknown  | crashed | 503 b  | 503 c  | 503 a  | 503 c  | 404    | 404    | 404
b left        | unknown  | nobody  | 503 b  | 503 c  | 503 a  | 503 c  | 404    | 404    | 404
only a        | named    | away    | 503 b  | 503 b  | a      | a      | 404 b  | 404 b  | 404 b
only a        | named    | crashed | 503 b  | 503 b  | 503 a  | 503 a  | 404 b  | 404 b  | 404 b
only a        | named    | nobody  | 503 b  | 503 b  | 503 a  | 503 a  | 404 b  | 404 b  | 503
only a        | recorded | away    | 503 b  | 503 b  | a      | a      | 404 b  | 404 b  | 404 b
only a        | recorded | crashed | 503 b  | 503 b  | 503 a  | 503 a  | 404 b  | 404 b  | 404 b
only a        | recorded | nobody  | 503 b  | 503 b  | 503 a  | 503 a  | 503    | 503    | 503
only a        | unknown  | away    | a      | a      | a      | a      | a      | a      | a
only a        | unknown  | crashed | 503 b  | 503 a  | 503 a  | 503 a  | 404 a  | 404 a  | 404 a
only a        | unknown  | nobody  | 503 b  | 503 a  | 503 a  | 503 a  | 503    | 503    | 503
only b        | named    | up      | b      | b      | -      | -      | b      | b      | b
only b        | named    | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
only b        | named    | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 503
only b        | recorded | up      | b      | b      | -      | -      | b      | b      | b
only b        | recorded | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
only b        | recorded | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 503    | 503    | 503
only b        | unknown  | up      | b      | b      | -      | -      | b      | b      | b
only b        | unknown  | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
only b        | unknown  | nobody  | 503 b  | 503 b  | 503 a  | 503 b  | 503    | 503    | 503
none          | named    | up      | b      | b      | -      | -      | b      | b      | b
none          | named    | away    | 503 b  | 503 b  | a      | a      | 404 b  | 404 b  | 404 b
none          | named    | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
none          | named    | nobody  | 503 b  | 503 b  | 503 a  | 503    | 404 b  | 404 b  | 503
none          | recorded | up      | b      | b      | -      | -      | b      | b      | b
none          | recorded | away    | 503 b  | 503 b  | a      | a      | 404 b  | 404 b  | 404 b
none          | recorded | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
none          | recorded | nobody  | 503 b  | 503 b  | 503 a  | 503    | 503    | 503    | 503
none          | unknown  | up      | b      | b      | -      | -      | b      | b      | b
none          | unknown  | away    | a      | a      | a      | a      | a      | a      | a
none          | unknown  | crashed | 503 b  | 503 b  | 503 a  | 503 b  | 404 b  | 404 b  | 404 b
none          | unknown  | nobody  | 503 b  | 503 b  | 503 a  | 503 a  | 503    | 503    | 503
"""
CASES = [tuple(cell.strip() for cell in line.split("|")) for line in ROWS.strip().splitlines()[1:]]


def _registry(engines, b_is, down):
    registry = Registry()
    others = [] if b_is in ("nobody", "crashed") else ["a"] if engines is None else [e.name for e in engines.entries if e.name != "b"]
    if b_is == "up" and engines is None:
        others = []   # with no table one engine is UP at a time
    for name in [*others, *(["b"] if b_is == "up" or down else [])]:
        registry.register(name, "fake", [], f"/tmp/{name}.sock", 1, False, [])
    if down:
        registry.mark_down(registry.get("b"))
    return registry


async def _answer(gateway, keeper, path, doc):
    async def kept_by(_run_id):
        return keeper
    gateway.records = SimpleNamespace(keeper=kept_by)
    decision = await gateway._decide(path, b"", HEADERS, b"" if doc is None else orjson.dumps(doc))
    if not isinstance(decision, Reject):
        return decision.engine.name
    named = re.search(r"engine (?:named )?'(\w)'", decision.message)
    return f"{decision.status} {named[1]}" if named else str(decision.status)


@pytest.mark.parametrize("row", CASES, ids=lambda row: "-".join(row[:3]).replace(" ", "_"))
def test_where_a_request_about_a_run_of_b_goes(row):
    table, run_is, b_is, *cells = row
    engines = TABLES[table]
    for down in {"away": (False, True), "crashed": (True,)}.get(b_is, (False,)):
        store = SessionStore(None)
        sid = store.create_session([], {}, "t", None)
        run_id = "model_b_0123456789abcdef" if run_is == "named" else f"{sid}:train:3"
        if run_is == "recorded":
            store.add_model(sid, run_id, 3, "fake/b", "b")
        gateway = build_faces(config(engines=engines), _registry(engines, b_is, down), store).sdk.state.gateway
        delete = f"/api/v1/training_runs/{run_id}/checkpoints/weights/w", None
        load = "/api/v1/load_weights", {"session_id": sid, "model_seq_id": 7, "path": f"tinker://{run_id}/weights/w", "optimizer": False}
        asked = [(keeper, *op) for keeper in (Keeper("b", "fake/b"), Keeper("a", "fake/b"), None) for op in (delete, load)]
        asked.append((None, "/api/v1/optim_step", {"model_id": run_id}))
        got = ["-" if cell == "-" else asyncio.run(_answer(gateway, *ask)) for cell, ask in zip(cells, asked, strict=True)]
        assert got == cells, f"b {'DOWN' if down else b_is}"
