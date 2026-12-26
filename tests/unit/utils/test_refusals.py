"""Refused input remains representable in FastAPI's validation error body."""
import json
import math

from fastapi.exceptions import RequestValidationError

from tinkercloud.training.utils.refusals import validation_refusal


def test_invalid_bytes_are_escaped_before_fastapi_encodes_the_error():
    """Catches FastAPI's strict bytes decoder, including nested bytes and dictionary keys."""
    error = {"type": "json_invalid", "loc": ["body", 0], "msg": "Invalid JSON",
             "input": {b"\xff": [b"caf\xc3\xa9\xfe", b"valid"]},
             "ctx": {"error": ValueError("Invalid JSON")}}
    response = validation_refusal(RequestValidationError([error]))
    assert response.status_code == 422
    assert response.media_type == "application/json"
    assert json.loads(response.body) == {"detail": [{
        **error, "input": {"\\xff": ["café\\xfe", "valid"]}, "ctx": {"error": {}}}]}
    assert error["input"] == {b"\xff": [b"caf\xc3\xa9\xfe", b"valid"]}


def test_surrogate_keys_and_values_and_non_finite_numbers_can_be_echoed():
    """Catches UTF-8 rendering after jsonable_encoder, without replacing Unicode or losing float names."""
    refused = {"\ud800": ["café 😀", {"nested": "\udfff"}, math.inf, -math.inf, math.nan, 1.25]}
    response = validation_refusal(RequestValidationError([
        {"type": "missing", "loc": ["body", "model_id"], "msg": "Field required", "input": refused}]))
    assert response.status_code == 422
    assert json.loads(response.body)["detail"][0]["input"] == {
        "\ud800": ["café 😀", {"nested": "\udfff"}, "inf", "-inf", "nan", 1.25]}
