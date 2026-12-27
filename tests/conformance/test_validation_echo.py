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


@pytest.mark.parametrize("kind", ["zero", "invalid-utf8", "protobuf"])
def test_a_large_binary_body_has_a_bounded_validation_echo(server, kind):
    """Catches whole-body expansion for NUL/invalid bytes and a real protobuf request mislabeled as JSON."""
    body = (b"\xff" if kind == "invalid-utf8" else b"\x00") * 5_000_000
    if kind == "protobuf":
        from tinkercloud.training.proto import tinker_public_pb2 as pb

        message = pb.ForwardBackwardRequest(model_id="m", loss_fn="cross_entropy", seq_id=255)
        message.data.add().model_input.add().encoded_text.tokens = body
        body = message.SerializeToString()
    response = server.post_raw("/api/v1/forward_backward", body, {"Content-Type": "application/json"})
    assert response.status_code == 422, response.status_code
    refused = response.json()
    error = refused["detail"][0]
    assert error["type"] == "json_invalid"
    suffix = f"... [first 1024 of {len(body)} bytes]"
    # Each preview byte needs at most six JSON bytes (NUL is escaped as \\u0000).
    metadata = {"detail": [{**error, "input": ""}]}
    fixed_size = len(json.dumps(metadata, ensure_ascii=True, separators=(",", ":")).encode())
    bound = fixed_size + 6 * 1024 + len(suffix)
    print(f"{server.mode} {kind}: request={len(body)} response={len(response.content)} bound={bound}")
    assert len(response.content) <= bound
    assert error["input"] == body[:1024].decode("utf-8", "backslashreplace") + suffix
