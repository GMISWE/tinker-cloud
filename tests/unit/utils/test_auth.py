"""utils.auth: the valid keys are AuthConfig.parsed_keys(), the one reading of the key setting that the
engine and the gateway share; no part of a key reaches the logs."""
import logging

import pytest
from fastapi import HTTPException

from tinkercloud.training.config import AuthConfig
from tinkercloud.training.utils.auth import APIKeyAuth, key_matches


def test_the_key_setting_is_parsed_in_one_place():
    # the accepted keys, and the one an engine and the gateway send each other: the first in sorted order
    assert AuthConfig(api_key=" tml-b , tml-a ,").parsed_keys() == (frozenset({"tml-a", "tml-b"}), "tml-a")
    assert AuthConfig(api_key=" , ").parsed_keys() == (frozenset(), None)
    assert AuthConfig(api_key="tml-a", enabled=False).parsed_keys() == (None, None)   # auth off
    assert APIKeyAuth(AuthConfig(api_key=" tml-b , tml-a ,")).valid_keys == {"tml-a", "tml-b"}


def test_a_rejected_key_is_not_logged(caplog):
    auth = APIKeyAuth(AuthConfig(api_key="tml-real-key"))
    with caplog.at_level(logging.WARNING), pytest.raises(HTTPException):
        auth.verify("tml-real-kez")
    assert "Invalid API key" in caplog.text and "tml-real" not in caplog.text


def test_a_key_that_is_not_utf8_is_refused_at_config_load():
    """Accepted, a key that does not encode (a lone surrogate from an environment variable's invalid UTF-8) made
    key_matches raise on every request: a 500 where a 200 or 401 was due. A non-ASCII key that encodes stays valid."""
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        AuthConfig(api_key="tml-a,tml-\udcff")
    assert AuthConfig(api_key="tml-ä").parsed_keys() == (frozenset({"tml-ä"}), "tml-ä")


def test_a_key_matches_only_a_configured_key_whole():
    keys = {"tml-a", "tml-b", "tml-c"}
    assert key_matches("tml-b", keys)                                       # right key, one of several
    assert not key_matches("tml-d", keys)                                   # wrong key
    assert not key_matches("tml-", keys) and not key_matches("tml-aa", keys)   # a prefix or an extension of a key
    assert not key_matches("", keys)                                        # empty key
    assert not key_matches("tml-a", frozenset())                            # no key configured
    # hmac.compare_digest refuses a str that is not ASCII (TypeError, a 500); a non-ASCII key is just wrong
    assert not key_matches("tml-\u00e4", keys)


def test_the_engine_compares_every_configured_key_in_constant_time(compared_keys):
    """A set lookup (`key in valid_keys`) passes every other test here; it calls compare_digest for no key."""
    auth = APIKeyAuth(AuthConfig(api_key="tml-a,tml-b"))
    assert auth.is_valid("tml-b")
    assert not auth.is_valid("tml-x")
    assert sorted(compared_keys) == [b"tml-a", b"tml-a", b"tml-b", b"tml-b"]


def test_the_engine_reads_the_key_from_the_configured_header():
    """A dependency that reads a fixed `x-api-key` passes every other test here, which all use the default header;
    with another header configured it refuses every keyed request, the gateway's own included."""
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient

    from tinkercloud.training.core.dependencies import verify_api_key_dep

    app = FastAPI()
    app.state.auth = APIKeyAuth(AuthConfig(api_key="tml-a", api_key_header="X-Tinker-Key"))

    @app.get("/keyed", dependencies=[Depends(verify_api_key_dep)])
    def keyed():
        return {}

    with TestClient(app) as c:
        assert c.get("/keyed", headers={"X-Tinker-Key": "tml-a"}).status_code == 200
        assert c.get("/keyed", headers={"X-API-Key": "tml-a"}).status_code == 401
