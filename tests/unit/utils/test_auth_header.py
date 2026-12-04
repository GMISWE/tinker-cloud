"""The header that carries the API key: `AuthConfig.api_key_header`, which the gateway sends its key under and
the engine reads."""
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from tinkercloud.training.config import AuthConfig
from tinkercloud.training.core.dependencies import verify_api_key_dep
from tinkercloud.training.utils.auth import APIKeyAuth


def test_the_engine_reads_the_key_from_the_configured_header():
    """A dependency that reads a fixed `x-api-key` passes every other auth test, which all use the default header;
    with another header configured it refuses every keyed request, the gateway's own included."""
    app = FastAPI()
    app.state.auth = APIKeyAuth(AuthConfig(api_key="tml-a", api_key_header="X-Tinker-Key"))

    @app.get("/keyed", dependencies=[Depends(verify_api_key_dep)])
    def keyed():
        return {}

    with TestClient(app) as c:
        assert c.get("/keyed", headers={"X-Tinker-Key": "tml-a"}).status_code == 200
        assert c.get("/keyed", headers={"X-API-Key": "tml-a"}).status_code == 401


@pytest.mark.parametrize("name", ["", " ", "X API Key", "X-API-Key:", "X-Ä-Key"])
def test_a_header_name_that_is_not_a_token_is_refused_at_config_load(name):
    """Accepted, such a name matches no header a client can send: every keyed request answered 401 at run time,
    with nothing at startup to say why."""
    with pytest.raises(ValueError, match="api_key_header"):
        AuthConfig(api_key="tml-a", api_key_header=name)


def test_a_token_header_name_loads():
    """A token check too strict (one that refuses `-`, or a capital) passes the refusal cases above and refuses the
    default header, so no server starts."""
    assert AuthConfig(api_key="tml-a").api_key_header == "X-API-Key"
    assert AuthConfig(api_key="tml-a", api_key_header="X-Tinker-Key").api_key_header == "X-Tinker-Key"
