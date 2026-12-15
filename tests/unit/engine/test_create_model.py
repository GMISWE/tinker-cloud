import threading

from .support import GatewayStub, done, started, traced


MODEL = "model_t_0000000000000001"
CREATE = "/api/v1/create_model"
HEADERS = {"X-Model-Id": MODEL}
BODY = {"session_id": "s", "model_seq_id": 0, "base_model": "fake/tiny", "lora_config": {"rank": 2}}


def test_create_returns_the_original_future_before_and_after_completion(tmp_path):
    with started(tmp_path) as c:
        hold = tmp_path / "gate" / f"{MODEL}.hold"
        hold.touch()
        try:
            first = c.post(CREATE, json=BODY, headers=HEADERS)
            assert first.status_code == 200, first.text
            retry = c.post(CREATE, json=BODY, headers=HEADERS)
            assert retry.status_code == 200 and retry.json() == first.json(), retry.text
            other = c.post(CREATE, json={**BODY, "lora_config": {"rank": 4}}, headers=HEADERS)
            assert other.status_code == 409, other.text
        finally:
            hold.unlink()
        assert done(c, first)["model_id"] == MODEL
        retry = c.post(CREATE, json=BODY, headers=HEADERS)
        assert retry.status_code == 200 and retry.json() == first.json(), retry.text
        saved = c.post("/api/v1/save_weights", json={"model_id": MODEL, "seq_id": 0, "path": "w"})
        assert done(c, saved)["path"]
    assert traced(tmp_path, "create_model") == [MODEL]


def test_create_resend_returns_the_failed_future_when_gateway_report_fails(tmp_path):
    sock = tmp_path / "gw.sock"
    with GatewayStub(str(sock), report_status=503) as gateway:
        threading.Thread(target=gateway.serve_forever, daemon=True).start()
        try:
            with started(tmp_path, sock) as c:
                (tmp_path / "gate" / f"{MODEL}.fail").touch()
                first = c.post(CREATE, json=BODY, headers=HEADERS)
                assert first.status_code == 200, first.text
                rid = first.json()["request_id"]
                event = f"/api/v1/retrieve_future/{rid}"
                failure = c.post(event, json={"request_id": rid})
                assert failure.status_code == 400 and "failed by" in failure.text, failure.text
                retry = c.post(CREATE, json=BODY, headers=HEADERS)
                assert retry.status_code == 200 and retry.json() == first.json(), retry.text
                assert gateway.reports == [MODEL, MODEL]
        finally:
            gateway.shutdown()


def test_create_resend_cannot_recreate_a_model_during_or_after_unload(tmp_path):
    with started(tmp_path) as c:
        done(c, c.post(CREATE, json=BODY, headers=HEADERS))
        hold = tmp_path / "gate" / f"{MODEL}.delete.hold"
        hold.touch()
        try:
            unload = c.post("/api/v1/unload_model", json={"model_id": MODEL})
            assert unload.status_code == 200, unload.text
            retry = c.post(CREATE, json=BODY, headers=HEADERS)
            assert retry.status_code == 409, retry.text
        finally:
            hold.unlink()
        done(c, unload)
        retry = c.post(CREATE, json=BODY, headers=HEADERS)
        assert retry.status_code == 400 and "was deleted" in retry.text, retry.text
    assert traced(tmp_path, "create_model") == [MODEL]
