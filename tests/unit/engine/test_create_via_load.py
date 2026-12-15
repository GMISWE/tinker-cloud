"""Create-via-load on the engine: the SDK resends a request whose answer it lost, so the same load again is
answered with the first one's future, while that create is held in the queue and after it has run, and the
backend creates the model once; another load naming the model is refused."""
import http.server
import socketserver
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from tests.datums import ce_datum

from .support import SOURCE, done as _done, engine as _engine, own_dir, traced


def _creates(tmp):
    return traced(tmp, "create_model")


def _age_future(tmp, request_id):
    """Age the scratch SQLite row so the engine's cleanup at the allowed minimum reaches it."""
    old = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=4)).isoformat()
    with closing(sqlite3.connect(own_dir(tmp) / "futures.db")) as conn:
        assert conn.execute("UPDATE futures SET created_at = ?, updated_at = ? WHERE request_id = ?",
                            (old, old, request_id)).rowcount == 1
        conn.commit()


def test_a_retried_create_via_load_is_the_first_requests_future(tmp_path):
    hold = tmp_path / "gate" / "s:train:1.hold"
    with _engine(tmp_path) as (c, path):
        load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
        hold.touch()
        first = c.post("/api/v1/load_weights", json=load)
        assert first.status_code == 200 and first.json()["model_id"] == "s:train:1", first.text
        retry = c.post("/api/v1/load_weights", json=load)   # the first create is held: queued, not run
        assert retry.status_code == 200 and retry.json() == first.json(), retry.text
        other = c.post("/api/v1/load_weights", json={**load, "optimizer": True})
        assert other.status_code == 400 and "taken by an earlier load_weights" in other.json()["error"], other.text
        assert _creates(tmp_path) == [SOURCE]
        hold.unlink()
        _done(c, first)
        retry = c.post("/api/v1/load_weights", json=load)   # the create has run
        assert retry.status_code == 200 and retry.json() == first.json(), retry.text
        other = c.post("/api/v1/load_weights", json={**load, "optimizer": True})
        assert other.status_code == 400 and "already exists" in other.json()["error"], other.text
    assert _creates(tmp_path) == [SOURCE, "s:train:1"]


class _Gateway(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """The gateway's control face as the engine sees it: every call answered 200, each `model_failed`
    (DELETE /engines/<name>/models/<id>) recorded, and the reply to the first one held while `hold` is set."""
    daemon_threads = True

    def __init__(self, path: str) -> None:
        self.reports: list = []
        self.hold = threading.Event()
        self.released = threading.Event()
        super().__init__(path, _GatewayHandler)


class _GatewayHandler(http.server.BaseHTTPRequestHandler):
    server: _Gateway

    def _answer(self) -> None:
        length = int(self.headers.get("content-length") or 0)   # a bodiless DELETE carries no content-length
        self.rfile.read(length)
        if self.command == "DELETE" and "/models/" in self.path:
            self.server.reports.append(self.path.rsplit("/", 1)[1])
            if len(self.server.reports) == 1 and self.server.hold.is_set():
                self.server.released.wait(timeout=30)
        body = b"{}"
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = do_DELETE = _answer

    def address_string(self) -> str:   # a unix socket has no peer address
        return "engine"

    def log_message(self, format, *args) -> None:
        pass


def test_a_resend_with_the_failed_create_report_in_flight_reports_too(tmp_path):
    """The failed create is marked on its future before it is reported. A resend that arrives while the
    first report's answer is still on its way (the gateway already dropped the row, the resend recorded
    it again, the future is still pending) reports too, so the row goes again."""
    gw_sock = tmp_path / "gw.sock"
    gateway = _Gateway(str(gw_sock))
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    try:
        with _engine(tmp_path, gw_sock) as (c, path):
            load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
            (tmp_path / "gate" / "s:train:1.fail").touch()
            gateway.hold.set()
            first = c.post("/api/v1/load_weights", json=load)
            assert first.status_code == 200, first.text
            deadline = time.time() + 30
            while not gateway.reports and time.time() < deadline:
                time.sleep(0.02)
            assert gateway.reports == ["s:train:1"]   # reported; its answer held
            retry = c.post("/api/v1/load_weights", json=load)
            assert retry.status_code == 200 and retry.json() == first.json(), retry.text
            assert gateway.reports == ["s:train:1", "s:train:1"]
            gateway.released.set()
            rid = first.json()["request_id"]
            failed = c.post(f"/api/v1/retrieve_future/{rid}", json={"request_id": rid})
            assert failed.status_code == 400 and "failed by" in failed.text, failed.text   # the create's own error
    finally:
        gateway.released.set()
        gateway.shutdown()
        gateway.server_close()


def test_a_resend_after_a_cleanup_of_futures_is_still_the_first_request(tmp_path):
    """cleanup_futures at any age used to delete the pending create-via-load future, and the resend
    then filed a second create of the model."""
    with _engine(tmp_path) as (c, path):
        load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
        hold = tmp_path / "gate" / "s:train:1.hold"
        hold.touch()
        first = c.post("/api/v1/load_weights", json=load)
        assert first.status_code == 200, first.text
        _age_future(tmp_path, first.json()["request_id"])
        cleanup = c.post("/api/v1/cleanup_futures", json={"max_age_hours": 3})
        assert cleanup.status_code == 200 and cleanup.json()["futures_cleaned"] == 0, cleanup.text
        retry = c.post("/api/v1/load_weights", json=load)
        assert retry.status_code == 200 and retry.json() == first.json(), retry.text
        hold.unlink()
        _done(c, first)
    assert _creates(tmp_path) == [SOURCE, "s:train:1"]


@pytest.mark.parametrize("operation", ["forward", "forward_backward", "optim_step"])
def test_cleanup_does_not_make_a_trained_model_loadable_again(tmp_path, operation):
    """Once the last training future aged out, an ordinary load could replace the live model's weights."""
    with _engine(tmp_path) as (c, path):
        created = _done(c, c.post("/api/v1/load_weights", json={"session_id": "s", "model_seq_id": 1, "path": path}))
        model_id = created["model_id"]
        body = {"adam_params": {}} if operation == "optim_step" else {
            f"{operation}_input": {"data": [ce_datum([1, 2]).model_dump(by_alias=True)]}}
        submitted = c.post(f"/api/v1/{operation}", json={"model_id": model_id, "seq_id": 1, **body})
        _done(c, submitted)
        _age_future(tmp_path, submitted.json()["request_id"])
        cleanup = c.post("/api/v1/cleanup_futures", json={"max_age_hours": 3})
        assert cleanup.status_code == 200 and cleanup.json()["futures_cleaned"] == 1, cleanup.text
        load = c.post("/api/v1/load_weights", json={"model_id": model_id, "seq_id": 2, "path": path})
        assert load.status_code == 400 and "already trained" in load.json()["error"], load.text
    assert traced(tmp_path, "load_checkpoint") == [model_id]


def test_a_resend_after_delete_of_the_model_is_refused_naming_the_deletion(tmp_path):
    """The first request's future is completed, but its model is gone: answering with that future
    told the SDK the model exists, and its next call failed on a model that does not."""
    with _engine(tmp_path) as (c, path):
        load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
        _done(c, c.post("/api/v1/load_weights", json=load))
        assert c.post("/api/v1/delete_model", json={"model_id": "s:train:1"}).status_code == 200
        retry = c.post("/api/v1/load_weights", json=load)
        assert retry.status_code == 400 and "was deleted" in retry.json()["error"], retry.text
    assert _creates(tmp_path) == [SOURCE, "s:train:1"]


def test_a_resend_after_delete_of_a_model_whose_load_failed_is_refused_naming_the_deletion(tmp_path):
    """The create worked and the load into it failed, so the future is failed but no create failed;
    the model is then deleted. The resend is refused like any resend after a delete, not reported as
    a failed create and answered with the failed future."""
    with _engine(tmp_path) as (c, path):
        load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
        (tmp_path / "gate" / "s:train:1.load.fail").touch()
        first = c.post("/api/v1/load_weights", json=load)
        assert first.status_code == 200, first.text
        rid = first.json()["request_id"]
        failed = c.post(f"/api/v1/retrieve_future/{rid}", json={"request_id": rid})
        assert failed.status_code == 400 and "load into s:train:1 failed" in failed.text, failed.text
        assert c.post("/api/v1/delete_model", json={"model_id": "s:train:1"}).status_code == 200
        retry = c.post("/api/v1/load_weights", json=load)
        assert retry.status_code == 400 and "was deleted" in retry.json()["error"], retry.text
    assert _creates(tmp_path) == [SOURCE, "s:train:1"]


def test_a_resend_after_delete_and_a_cleanup_of_futures_is_refused_naming_the_deletion(tmp_path):
    """A cleanup removes the first request's finished future, so the id read as never used: the resend
    created the deleted model again."""
    with _engine(tmp_path) as (c, path):
        load = {"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False}
        first = c.post("/api/v1/load_weights", json=load)
        _done(c, first)
        assert c.post("/api/v1/delete_model", json={"model_id": "s:train:1"}).status_code == 200
        _age_future(tmp_path, first.json()["request_id"])
        cleanup = c.post("/api/v1/cleanup_futures", json={"max_age_hours": 3})
        assert cleanup.status_code == 200 and cleanup.json()["futures_cleaned"] == 1, cleanup.text
        retry = c.post("/api/v1/load_weights", json=load)
        assert retry.status_code == 400 and "was deleted" in retry.json()["error"], retry.text
    assert _creates(tmp_path) == [SOURCE, "s:train:1"]
