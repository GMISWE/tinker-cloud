from training.utils.helpers import CREATE_FAILED_HEADER

from .support import done, started, traced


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


def test_a_failed_create_is_named_to_the_gateway_on_its_poll_and_on_a_resend(tmp_path):
    """Catches a failed `create_model` whose row nothing drops, so that its model_seq_id stays taken."""
    with started(tmp_path) as c:
        (tmp_path / "gate" / f"{MODEL}.fail").touch()
        first = c.post(CREATE, json=BODY, headers=HEADERS)
        assert first.status_code == 200 and CREATE_FAILED_HEADER not in first.headers, first.text
        rid = first.json()["request_id"]
        failure = c.post(f"/api/v1/retrieve_future/{rid}", json={"request_id": rid})
        assert failure.status_code == 400 and "failed by" in failure.text, failure.text
        retry = c.post(CREATE, json=BODY, headers=HEADERS)
        assert retry.status_code == 200 and retry.json() == first.json(), retry.text
        assert failure.headers[CREATE_FAILED_HEADER] == retry.headers[CREATE_FAILED_HEADER] == MODEL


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
