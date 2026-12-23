"""How a setting reaches the server: its flag, else its environment variable, else its default; every source
validated; the entry point builds the configuration once, and a runtime value makes a new one."""
import argparse
import inspect
import logging
import os
import re
import socket

import pytest

from training import config as config_module
from training.config import TrainingConfig, load_config
from training.engine import __main__ as engine_main
from training.env_config import EnvConfig
from training.gateway import __main__ as gateway_main
from training import __main__ as single_module


def _load(argv, environ):
    config, _ = load_config(argparse.ArgumentParser(), ["backend", "server"], argv, environ)
    return config


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    """A development environment under tmp_path: no variable of the deployment's leaks into the entry point."""
    for var in ("ENV", "TINKERCLOUD_DEPLOYMENT", "TINKER_API_KEY", "TINKERCLOUD_URL_SIGNING_KEY", "TINKERCLOUD_BACKEND",
                "TINKERCLOUD_ENGINE_NAME", "TINKERCLOUD_CONTROL_SOCKET", "TINKERCLOUD_GATEWAY_WORKERS",
                "TINKERCLOUD_ENGINES", "TRAINING_HOST", "TRAINING_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("METADATA_DIR", str(tmp_path / "meta"))
    monkeypatch.setenv("TINKERCLOUD_CHECKPOINT_BASE", str(tmp_path / "ckpt"))
    monkeypatch.setenv("SESSION_TIMEOUT_S", "-1")
    monkeypatch.setattr(config_module, "_config", None)   # the entry point sets the process-wide config
    return tmp_path


def test_a_flag_beats_the_environment_and_the_environment_beats_the_default():
    """Catches from_env applying the environment after the flags: `--port 9000` with TRAINING_PORT=8001 would
    bind 8001, and every test that sets only one of them passes."""
    config = _load(["--port", "9000"], {"TRAINING_PORT": "8001", "TRAINING_HOST": "127.0.0.2"})
    assert (config.server.port, config.server.source_of("port")) == (9000, "flag --port")
    assert (config.server.host, config.server.source_of("host")) == ("127.0.0.2", "env TRAINING_HOST")
    assert (config.server.log_level, config.server.source_of("log_level")) == ("INFO", "default")
    config = _load([], {"TRAINING_PORT": "8001"})
    assert (config.server.port, config.server.source_of("port")) == (8001, "env TRAINING_PORT")


def test_an_empty_or_blank_variable_counts_as_unset():
    """Catches an empty variable read as a value: TRAINING_PORT="" would fail int parsing and stop the server, and
    TINKERCLOUD_BACKEND="" would be refused as an unknown backend, where unset gives the default."""
    config = TrainingConfig.from_env(environ={"TRAINING_PORT": "  ", "TINKERCLOUD_BACKEND": ""})
    assert (config.server.port, config.backend.backend_type) == (8000, "miles")
    assert (config.server.source_of("port"), config.backend.source_of("backend_type")) == ("default", "default")


def test_a_config_from_a_given_mapping_reads_only_that_mapping(monkeypatch):
    """Catches a field default or a section that reads os.environ itself: the port would be 8001 here, though the
    mapping the configuration was built from does not name TRAINING_PORT."""
    monkeypatch.setenv("TRAINING_PORT", "8001")
    assert TrainingConfig.from_env(environ={}).server.port == 8000
    assert _load([], {}).server.port == 8000


def test_a_flag_passes_the_fields_validation(clean_env, capsys):
    """Catches a flag written onto the built config after validation, as the entry points did: `--backend bogus`
    or `--name Bad-Name` would reach the server unchecked."""
    with pytest.raises(SystemExit) as exc:
        single_module.main(["--backend", "bogus"])
    assert exc.value.code == 2
    assert "BackendConfig.backend_type: Value error, Unsupported backend: 'bogus'" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        engine_main.main(["--name", "Bad-Name", "--backend", "fake", "--socket-dir", str(clean_env / "s")])
    assert exc.value.code == 2
    assert "EngineConfig.name: Value error, engine name 'Bad-Name'" in capsys.readouterr().err


def test_a_variable_or_flag_that_names_no_field_refuses_the_class():
    """Catches a field renamed with its ENV or FLAGS key left behind: the variable would be read by nothing, and a
    deployment that sets it would run on the default without a word."""
    with pytest.raises(TypeError, match=r"Bad\.ENV names no field: \['prot'\]"):
        class Bad(EnvConfig):
            ENV = {"prot": "X_PORT"}
            port: int = 1
    with pytest.raises(TypeError, match=r"Worse\.FLAGS names no field: \['prot'\]"):
        class Worse(EnvConfig):
            FLAGS = {"prot": "--port"}
            port: int = 1


def test_replace_returns_a_validated_copy_and_leaves_the_original():
    """Catches a runtime value (the bound socket, the engine's name) written into the configuration other code
    already holds, or written without its field's validation."""
    config = TrainingConfig.from_env(environ={})
    named = config.replace(("engine", "name"), "fake")
    assert (named.engine.name, config.engine.name) == ("fake", None)
    assert named.engine.source_of("name") == "set at startup"
    with pytest.raises(ValueError, match="lowercase"):
        config.replace(("engine", "name"), "Bad-Name")


def test_the_config_cannot_be_edited_in_place():
    """Catches a section left mutable: code that holds the configuration would see a value another writer set."""
    config = TrainingConfig.from_env(environ={})
    with pytest.raises(ValueError, match="frozen"):
        config.server.port = 1   # type: ignore[misc]
    with pytest.raises(ValueError, match="frozen"):
        config.session_timeout_s = 1.0   # type: ignore[misc]


def test_a_value_inside_the_config_cannot_be_edited_in_place():
    """Catches a frozen config that holds a mutable list, dict or model: a supported model renamed, a backend
    override added or an engine's GPUs changed through it would reach every holder of the configuration."""
    config = TrainingConfig.from_env({"engine": {"gpus": "0,1"}}, environ={
        "TINKERCLOUD_BACKEND_OVERRIDES": '{"x": {"y": 1}}',
        "TINKERCLOUD_ENGINES": '[{"name": "a", "backend": "fake", "gpus": [0], "base_models": ["m"]}]'})
    with pytest.raises(ValueError, match="frozen"):
        config.supported_models[0].model_name = "z"   # type: ignore[misc]
    with pytest.raises(TypeError):
        config.supported_models[0] = config.supported_models[0]   # type: ignore[index]
    assert config.engines is not None
    with pytest.raises(ValueError, match="frozen"):
        config.engines.entries[0].name = "b"   # type: ignore[misc]
    with pytest.raises(AttributeError):
        config.engines.entries[0].gpus.append(1)   # type: ignore[union-attr]
    with pytest.raises(AttributeError):
        config.engine.gpus.append(2)   # type: ignore[union-attr]
    overrides = config.backend.overrides()
    overrides["x"]["y"] = 2   # the caller's own copy
    assert config.backend.overrides() == {"x": {"y": 1}}


def test_the_earlier_production_switch_refuses_to_start_alone(capsys):
    """Catches a deployment that still sets ENV=production starting as development, with the dev API key and
    Ray without token auth accepted, after the switch was renamed (a blank new switch is unset, as every variable);
    and POSIX sh's own ENV refused."""
    for env in ({"ENV": "production"}, {"ENV": "production", "TINKERCLOUD_DEPLOYMENT": " "}):
        with pytest.raises(SystemExit) as exc:
            _load([], env)
        assert exc.value.code == 2
        assert "TINKERCLOUD_DEPLOYMENT" in capsys.readouterr().err
    assert _load([], {"ENV": "/etc/shinit_v2"}).deployment == "development"   # POSIX sh's own ENV


def test_a_refused_value_is_named_but_not_printed(capsys):
    """Catches a usage error that prints pydantic's input_value: an API key list refused for invalid UTF-8 would
    reach stderr, and the pod log, in full."""
    with pytest.raises(SystemExit):
        _load([], {"TINKER_API_KEY": "tml-secret,tml-\udcff"})
    err = capsys.readouterr().err
    assert "AuthConfig.api_key: Value error, An API key must be valid UTF-8" in err
    assert "tml-secret" not in err


# entry point -> (its module, the serving coroutine it awaits last, its arguments under tmp)
ENTRIES = {
    "single": (single_module, "serve_single", lambda tmp: ["--backend", "fake", "--host", "127.0.0.1",
                                                          "--port", str(_free_port())]),
    "engine": (engine_main, "serve", lambda tmp: ["--name", "t", "--backend", "fake", "--socket-dir", str(tmp / "s")]),
    "gateway": (gateway_main, "serve", lambda tmp: ["--host", "127.0.0.1", "--port", str(_free_port()),
                                                     "--control-socket", str(tmp / "gw.sock")]),
}


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_a_development_server_signs_with_a_key_of_its_own_and_warns_once(entry, clean_env, monkeypatch, caplog):
    """Catches the development warnings repeated by each startup value the entry point sets (the engine name, the
    sockets), and a server that signs external-weights URLs with no key or a shared one."""
    module, serving, argv = ENTRIES[entry]
    started = {}

    async def record(config, *sockets, **_):
        started["config"] = config
        for s in sockets:
            s.close()
    monkeypatch.setattr(module, serving, record)
    with caplog.at_level(logging.WARNING, logger=config_module.__name__):
        module.main(argv(clean_env))
    key = started["config"].external_weights
    assert re.fullmatch(r"[0-9a-f]{64}", key.url_signing_key), key.url_signing_key
    assert key.source_of("url_signing_key") == "set at startup"
    messages = [r.getMessage() for r in caplog.records]
    assert messages.count("Using default development API key") == 1, messages
    assert sum("TINKERCLOUD_URL_SIGNING_KEY unset" in m for m in messages) == 1, messages


def test_importing_the_app_module_builds_no_configuration():
    """Catches a module-level create_app(): the configuration would be read from the environment at import, before
    the entry point parses its flags, and a bad variable the flag overrides would stop the import."""
    from training import api
    assert not hasattr(api, "app")
    config = inspect.signature(api.create_app).parameters["config"]
    assert config.default is inspect.Parameter.empty


def test_the_gateway_refuses_a_configuration_without_a_signing_key(tmp_path):
    """Catches a configuration built outside load_config (from_env, a constructor) serving with an empty URL signing
    key: anyone can compute HMAC-SHA256 under the empty key and download any checkpoint file without an API key."""
    from training.gateway import app as gateway_app
    from training.gateway.registry import Registry
    state = {"TINKERCLOUD_STATE_URL": os.environ["TINKERCLOUD_STATE_URL"], "METADATA_DIR": str(tmp_path)}
    with pytest.raises(ValueError, match="no URL signing key"):
        gateway_app.build_faces(TrainingConfig.from_env(environ=state), Registry())
    gateway_app.build_faces(TrainingConfig.from_env({"external_weights": {"url_signing_key": "k"}}, environ=state), Registry())
