"""Both validation handlers answer 422 even when the refused input needs JSON escapes."""
import json

import pytest

@pytest.mark.parametrize("as_proto,headers", [
    pytest.param(False, {"Content-Type": "application/json"}, id="invalid-utf8"),
    pytest.param(True, {"Content-Type": "application/json"}, id="proto-labelled-json"),
    pytest.param(True, {}, id="proto-without-content-type"),
])
def test_a_non_json_forward_backward_body_is_422_with_its_escaped_input(server, as_proto, headers):
    """The manually parsed engine route echoes raw bytes for invalid JSON and Content-Type mismatches."""
    if as_proto:
        from tinkercloud.training.proto import tinker_public_pb2 as pb

        body = pb.ForwardBackwardRequest(model_id="m", loss_fn="cross_entropy", seq_id=255).SerializeToString()
    else:
        body = b"\xff\xfe\x00"
    response = server.post_raw("/api/v1/forward_backward", body, headers)
    assert response.status_code == 422, (response.status_code, response.text)
    error = response.json()["detail"][0]
    assert error["type"] == "json_invalid"
    assert error["input"] == body.decode("utf-8", "backslashreplace")


@pytest.mark.parametrize("path,missing", [
    pytest.param("/api/v1/session_heartbeat", "session_id", id="gateway-validation"),
    pytest.param("/api/v1/optim_step", "model_id", id="engine-validation"),
])
def test_a_missing_field_echoes_surrogate_keys_and_values_without_losing_unicode(server, path, missing):
    """The gateway and engine must both escape nested surrogate keys and values, not replace them."""
    body = {"\ud800": ["café 😀", {"nested": "\udfff"}]}
    response = server.post_raw(path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    assert response.status_code == 422, (response.status_code, response.text)
    error = next(error for error in response.json()["detail"] if error["loc"] == ["body", missing])
    assert error["type"] == "missing"
    assert error["input"] == body
