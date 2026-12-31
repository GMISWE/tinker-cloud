"""Answers the gateway and an engine give alike: a request that does not validate, and a state server that cannot serve."""
import json
import logging
import math
from typing import Any

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from tinkercloud_state_client import StateUnavailable

logger = logging.getLogger(__name__)
_BYTE_PREVIEW_LIMIT = 1024


def _name_non_finite(value: Any) -> Any:
    """Nested dicts, lists and tuples with non-finite floats named 'nan', 'inf' or '-inf'; tuples become JSON arrays."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _name_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_name_non_finite(item) for item in value]
    return value


def _preview_bytes(value: bytes) -> str:
    """Decode at most 1 KiB and mark incomplete previews with the total byte count."""
    preview = value[:_BYTE_PREVIEW_LIMIT].decode("utf-8", "backslashreplace")
    if len(value) > _BYTE_PREVIEW_LIMIT:
        preview += f"... [first {_BYTE_PREVIEW_LIMIT} of {len(value)} bytes]"
    return preview


def validation_refusal(exc: RequestValidationError) -> Response:
    """FastAPI's 422 body, with non-finite floats named and bytes previewed up to 1 KiB with invalid UTF-8 escaped.
    JSON Unicode escapes preserve lone surrogates in the refused input, including dictionary keys."""
    errors = jsonable_encoder(exc.errors(), custom_encoder={bytes: _preview_bytes})
    body = json.dumps({"detail": _name_non_finite(errors)}, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return Response(status_code=422, content=body, media_type="application/json")


def refuse_lone_surrogates(field: str, value: Any) -> None:
    """400 naming `field` when a string in `value`, a JSON value the server is about to store, holds a lone surrogate:
    JSON's \\ud800 parses, but no response holding it can be encoded, so every later read of the record answers 500."""
    try:
        json.dumps(value, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        raise HTTPException(status_code=400, detail=f"{field} holds a lone surrogate, which is not valid Unicode") from None


def state_refusal(exc: Exception, path: str) -> JSONResponse:
    """503 while the state server does not answer; 500 for an error it answers with (its memory is full). The SDK
    retries both. The client gets a message of ours for the first: its own text is an errno's, such as "broken pipe"."""
    logger.error("State server: %s: %s", type(exc).__name__, exc)
    status, message = ((503, "the state server does not answer; retry") if isinstance(exc, StateUnavailable)
                       else (500, f"the state server refused: {exc}"))
    return JSONResponse(status_code=status, content={"error": message, "status_code": status, "path": path})
