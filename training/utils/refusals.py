"""Answers the gateway and an engine give alike: a request that does not validate, and a state server that cannot serve."""
import json
import logging
import math
from typing import Any

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from tinkercloud_state_client import StateUnavailable

logger = logging.getLogger(__name__)


def _name_non_finite(value: Any) -> Any:
    """Nested dicts, lists and tuples with non-finite floats named 'nan', 'inf' or '-inf'; tuples become JSON arrays."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _name_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_name_non_finite(item) for item in value]
    return value


def validation_refusal(exc: RequestValidationError) -> JSONResponse:
    """FastAPI's own 422 body, with each float that is not finite written as its name: the body echoes the
    input it refused, JSON has no NaN or Infinity, and the server's parser reads both."""
    return JSONResponse(status_code=422, content={"detail": _name_non_finite(jsonable_encoder(exc.errors()))})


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
