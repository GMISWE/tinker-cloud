"""What the gateway refuses to start with."""
import re

import pytest

from training.gateway import sockets
from training.gateway.app import build_faces
from training.gateway.registry import Registry
from training.gateway.serve import preflight

from .support import config


def test_auth_enabled_with_no_key_fails_at_startup():
    """A gateway that would answer 401 to everything never starts: the empty key set is missing config."""
    cfg = config("aiohttp").replace(("auth", "api_key"), " , ,")
    with pytest.raises(ValueError, match="names no key"):
        build_faces(cfg, Registry())


def test_a_pool_the_engine_sockets_queue_cannot_hold_fails_at_startup(monkeypatch):
    """Catches an explicit --pool that the engine socket's listen queue cannot hold being used as given, or cut
    without a word: on macOS the connects past the queue are refused and the live engine is marked DOWN. The
    refusal names the largest pool the host takes."""
    monkeypatch.setattr(sockets, "listen_limit", lambda: 128)
    cfg = config("aiohttp", pool_size=200)
    message = ("--pool 200 with 1 worker(s) opens up to 200 connections to one engine; the host queues 128 on a "
               "socket (somaxconn) and the gateway keeps one for its probe, so --pool may be at most 127")
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        build_faces(cfg, Registry())


def test_more_workers_than_the_engine_sockets_queue_has_slots_fail_at_startup(monkeypatch):
    """Catches a share of the queue that rounds down to no connection: aiohttp reads a connector limit of 0 as no
    limit at all, so the workers would open past the queue again and a live engine would be marked DOWN."""
    monkeypatch.setattr(sockets, "listen_limit", lambda: 128)
    cfg = config("aiohttp", workers=128)
    message = ("--workers 128 share the host's socket queue of 128 (somaxconn), less one for the gateway's probe: "
               "fewer than one connection to an engine each")
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        build_faces(cfg, Registry())


def test_a_pool_that_does_not_fit_stops_the_gateway_before_any_worker_starts(monkeypatch, capsys, tmp_path):
    """Catches the refusal reaching only the workers: each spawned worker builds its own faces, so a split gateway
    would start, lose every worker to the same error and print it once per worker. The parent says it once."""
    monkeypatch.setattr(sockets, "listen_limit", lambda: 128)
    cfg = config("aiohttp", pool_size=200).replace(("storage", "metadata_dir"), tmp_path)
    with pytest.raises(SystemExit) as exited:
        preflight(cfg)
    assert exited.value.code == 1
    assert capsys.readouterr().err == (
        "gateway: --pool 200 with 1 worker(s) opens up to 200 connections to one engine; the host queues 128 on a "
        "socket (somaxconn) and the gateway keeps one for its probe, so --pool may be at most 127\n")
