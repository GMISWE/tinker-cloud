"""TrainingConfig: malformed SUPPORTED_MODELS is a startup error; every field validator
checks the value the environment supplies, not only one passed in explicitly."""
import pytest


def _load(env):
    from tinkercloud.training.config import TrainingConfig
    return TrainingConfig.from_env(environ=env)


@pytest.mark.parametrize("key", ["tml-dev-key", "", " , ", "real-key,tml-dev-key"])
def test_production_refuses_a_key_list_that_is_empty_or_holds_the_dev_key(key):
    env = {"TINKERCLOUD_DEPLOYMENT": "production", "TINKER_API_KEY": key, "RAY_AUTH_MODE": "token",
           "TINKERCLOUD_URL_SIGNING_KEY": "a-signing-key"}
    with pytest.raises(ValueError, match="Production requires a secure API key"):
        _load(env)


def test_production_takes_operator_api_keys_and_development_the_default():
    production = {"TINKERCLOUD_DEPLOYMENT": "production", "RAY_AUTH_MODE": "token", "TINKERCLOUD_URL_SIGNING_KEY": "a-signing-key"}
    for key in ("an-operator-key", "key-a, key-b"):
        assert _load({**production, "TINKER_API_KEY": key}).auth.api_key == key
    assert _load({}).auth.api_key == "tml-dev-key"


def test_public_base_url_from_the_environment_loses_its_trailing_slash():
    assert _load({"TINKERCLOUD_PUBLIC_BASE_URL": "https://tinker.example.com/"}).external_weights.public_base_url \
        == "https://tinker.example.com"


def test_an_unknown_backend_in_the_environment_is_a_startup_error():
    with pytest.raises(ValueError, match="Unsupported backend: 'bogus'"):
        _load({"TINKERCLOUD_BACKEND": "bogus"})
    assert _load({"TINKERCLOUD_BACKEND": "fake"}).backend.backend_type == "fake"


def test_ray_address_is_ray_address_or_a_local_head():
    # Kubernetes sets RAY_HEAD_SERVICE_HOST beside any Service named ray-head
    assert _load({"RAY_HEAD_SERVICE_HOST": "ray-head"}).ray.address is None   # ray.init(address=None): a local head
    assert _load({"RAY_ADDRESS": "ray://elsewhere:10001"}).ray.address == "ray://elsewhere:10001"


def test_malformed_supported_models_is_a_startup_error():
    with pytest.raises(ValueError, match="SUPPORTED_MODELS"):
        _load({"SUPPORTED_MODELS": "{not json"})
    assert _load({"SUPPORTED_MODELS": '[{"model_name": "m", "max_context_length": 8}]'}).supported_models[0].model_name == "m"


_PRODUCTION = {"TINKERCLOUD_DEPLOYMENT": "production", "TINKER_API_KEY": "an-operator-key", "TINKERCLOUD_URL_SIGNING_KEY": "a-signing-key"}


@pytest.mark.parametrize("mode", [None, "", "disabled"])
def test_production_refuses_ray_auth_off(mode):
    env = dict(_PRODUCTION) if mode is None else {**_PRODUCTION, "RAY_AUTH_MODE": mode}
    with pytest.raises(ValueError, match="RAY_AUTH_MODE"):
        _load(env)


def test_production_takes_ray_auth_token():
    assert _load({**_PRODUCTION, "RAY_AUTH_MODE": "token"}).ray.auth_mode == "token"


def test_development_takes_ray_auth_unset():
    assert _load({}).ray.auth_mode is None


def test_trusted_remote_code_models_are_read_from_the_environment_at_startup():
    assert _load({}).trust_remote_code_models == frozenset()
    assert _load({"TINKERCLOUD_TRUST_REMOTE_CODE_MODELS": " org/model , /data/other ,"}).trust_remote_code_models \
        == {"org/model", "/data/other"}
