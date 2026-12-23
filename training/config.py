"""
The server's configuration: one `TrainingConfig`, loaded once by the entry point (`load_config`).

Every section is an `EnvConfig` (training/env_config.py): a field takes its command-line flag, else its environment
variable, else its default, and every value passes validation whatever its source. Nothing below reads the
environment by itself.
"""
import argparse
import json
import logging
import os
import re
import secrets
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Literal, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .env_config import EnvConfig

logger = logging.getLogger(__name__)

# The key a server takes when TINKER_API_KEY is unset; production refuses to start with it.
DEV_API_KEY = "tml-dev-key"

def is_engine_name(name: str) -> bool:
    """Whether `name` can live inside an id: lowercase ASCII letters, digits, underscores; not empty."""
    return re.fullmatch(r"[a-z0-9_]+", name) is not None


def valid_engine_name(name: str) -> str:
    """`name` if it is an engine name, else ValueError."""
    if not is_engine_name(name):
        raise ValueError(f"engine name {name!r}: lowercase letters, digits and underscores only")
    return name


# backend_type -> (module relative to training.backends, class name). Strings only, so the
# gateway validates TINKERCLOUD_BACKEND without importing training.backends;
# training.backends.factory imports the class.
BACKEND_CLASSES = {
    "miles": (".miles.backend", "MilesBackend"),
    "nemo_rl": (".nemo_rl.backend", "NemoRLBackend"),
    "verl": (".verl.backend", "VerlBackend"),
    "megatron_bridge": (".megatron_bridge.backend", "MegatronBridgeBackend"),
    "automodel": (".automodel.backend", "AutomodelBackend"),
    "fake": (".fake.backend", "FakeBackend"),  # deterministic CPU backend for protocol tests
    "mlx": (".mlx.backend", "MlxBackend"),
    "torchtitan": (".torchtitan.backend", "TorchtitanBackend"),
}


def split_csv_setting(setting: str) -> FrozenSet[str]:
    """The entries a comma-separated setting names (the keys of TINKER_API_KEY, the models of
    TINKERCLOUD_TRUST_REMOTE_CODE_MODELS): each stripped, empty ones dropped."""
    return frozenset(k.strip() for k in setting.split(",") if k.strip())


def _json_setting(name: str, value: Any) -> Any:
    """A JSON setting as the environment gives it (a string) parsed; a value already parsed (a test, a flag) as is."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not JSON: {exc}") from exc


class ModelInfo(BaseModel):
    """Information about a supported model."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(..., description="Model identifier/path")
    max_context_length: int = Field(..., description="Maximum context length")
    supports_lora: bool = Field(default=True, description="Whether LoRA is supported")
    model_params: Optional[float] = Field(default=None, description="Model size in billions")


# an engine's record directories, at METADATA_DIR in a release before engine directories, and an earlier release's own there
_RECORD_DIRS = ("training_runs", "checkpoints")


class StorageConfig(EnvConfig):
    """Storage configuration."""

    metadata_dir: Path = Field(default=Path("/data/metadata"), description="The gateway's sessions and engines DBs; each engine's futures DB under engines/<name>/. An engine "
                                  "start copies the training-run and checkpoint records an earlier release kept as files there, "
                                  "or, in a one-engine deployment, at the root, into the state server")
    checkpoint_base: Path = Field(default=Path("/data/checkpoints"),
                                  description="Root of every model's checkpoints "
                                  "(one directory per save, `<model>/saves/<id>/<name>/`) and native area (`<model>/native/`)")
    futures_db_name: str = Field(default="futures.db", description="SQLite database filename")
    max_future_age_hours: int = Field(default=24, description="Maximum age for futures before cleanup")
    state_url: Optional[str] = Field(default=None, description="The state server (Valkey) the gateway and every engine connect to; it holds "
                                     "the training runs and checkpoints, and neither starts without it. `scripts/lib/state_server.sh start <dir>` starts one and prints this value")

    ENV = {"metadata_dir": "METADATA_DIR", "checkpoint_base": "TINKERCLOUD_CHECKPOINT_BASE", "state_url": "TINKERCLOUD_STATE_URL"}

    @model_validator(mode="after")
    def _bytes_apart_from_records(self):
        # an engine start moves METADATA_DIR's record directories into its own: checkpoint bytes there would move too
        base = self.checkpoint_base.resolve()
        for name in _RECORD_DIRS:
            records = (self.metadata_dir / name).resolve()
            if base == records or records in base.parents:
                raise ValueError(f"TINKERCLOUD_CHECKPOINT_BASE {self.checkpoint_base} lies in {records}, where "
                                 f"an earlier release kept {name} records under METADATA_DIR {self.metadata_dir}; give it a directory apart")
        return self

    def engine_dir(self, name: str) -> Path:
        """Engine `name`'s own state: its futures store, and the records an earlier release kept as files. The
        gateway's files (`sessions.db`, `engines.db`) stay at `metadata_dir`."""
        return self.metadata_dir / "engines" / valid_engine_name(name)   # a name is a path segment

    def legacy_engine_files(self) -> List[Path]:
        """The engine files a release before `engine_dir` left at `metadata_dir` (the futures store with its WAL
        files, the training-run and checkpoint records), those that exist."""
        db = self.futures_db_name
        names = (*_RECORD_DIRS, db, f"{db}-wal", f"{db}-shm")
        return [self.metadata_dir / n for n in names if (self.metadata_dir / n).exists()]


class RayConfig(EnvConfig):
    """Ray cluster configuration."""

    address: Optional[str] = Field(default=None, description="Ray cluster address (RAY_ADDRESS), as ray.init takes it. The "
                                   "deploy's head runs no Ray Client server, so only a driver address (`auto`, "
                                   "`<ip>:<port>`) reaches it")
    auth_mode: Optional[str] = Field(default=None, description="RAY_AUTH_MODE as Ray reads it; `token` admits only processes "
                                     "holding the deployment's token. Production refuses any other value")
    dashboard_url: Optional[str] = Field(default=None, description="Ray dashboard URL for monitoring")
    namespace: str = Field(default="default", description="Ray namespace for isolation")
    timeout: int = Field(default=30, description="Connection timeout in seconds")
    ignore_reinit_error: bool = Field(default=True, description="Ignore Ray re-initialization errors")

    ENV = {"address": "RAY_ADDRESS", "auth_mode": "RAY_AUTH_MODE", "dashboard_url": "RAY_DASHBOARD_URL",
           "namespace": "RAY_NAMESPACE"}


class ServerConfig(EnvConfig):
    """Server configuration."""

    host: str = Field(default="0.0.0.0", description="bind host")
    port: int = Field(default=8000, description="bind port")
    log_level: str = Field(default="INFO", description="Logging level")
    access_log: bool = Field(default=False, description="Enable HTTP access logging")
    debug: bool = Field(default=False, description="An unexpected error's 500 carries its message")

    ENV = {"host": "TRAINING_HOST", "port": "TRAINING_PORT", "log_level": "KGATEWAY_LOG_LEVEL",
           "access_log": "KGATEWAY_ACCESS_LOG", "debug": "DEBUG"}
    FLAGS = {"host": "--host", "port": "--port"}

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()


_HTTP_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


class AuthConfig(EnvConfig):
    """Authentication configuration."""

    api_key: str = Field(default=DEV_API_KEY, description="The API keys a request may carry, comma-separated. Production refuses an "
                         "empty list or one that holds the development key `tml-dev-key`")
    api_key_header: str = Field(default="X-API-Key", description="Header name for API key")
    enabled: bool = Field(default=True, description="Enable API key authentication")

    ENV = {"api_key": "TINKER_API_KEY"}

    @field_validator("api_key_header")
    @classmethod
    def validate_api_key_header(cls, v):
        """An HTTP field name is a token (RFC 9110 5.1): no client can send a header named otherwise, and every
        keyed request would read as missing its key."""
        if not _HTTP_TOKEN.fullmatch(v):
            raise ValueError(f"api_key_header must be an HTTP header name, got {v!r}")
        return v

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v):
        """A key encodes as UTF-8, as key_matches compares it; invalid UTF-8 in the environment reads as lone
        surrogates, which do not. Production's refusal of the dev key is TrainingConfig's."""
        try:
            v.encode()
        except UnicodeEncodeError as e:
            raise ValueError("An API key must be valid UTF-8") from e
        return v

    def uses_dev_key(self) -> bool:
        keys = split_csv_setting(self.api_key)
        return not keys or DEV_API_KEY in keys

    def parsed_keys(self) -> "tuple[Optional[FrozenSet[str]], Optional[str]]":
        """The keys a request may carry (split_csv_setting of the setting) and the one
        key an engine and the gateway send each other: the first in sorted order, None when the
        setting names none. (None, None) when auth is off."""
        if not self.enabled:
            return None, None
        keys = split_csv_setting(self.api_key)
        return keys, min(keys) if keys else None


class ExternalWeightsConfig(EnvConfig):
    """Signed download URLs for external (HF-format) weights.

    The server serves the files itself (no object store); each URL carries an
    HMAC token bound to one file and an expiry (training/utils/signed_urls.py).
    """

    # Unset: load_config gives a per-process random key, so URLs die with the process (fine for one dev server; a
    # restart or a second replica invalidates them); create_app refuses a config without one. Production refuses to
    # start without it.
    url_signing_key: str = Field(default="", description="HMAC key for the signed download URLs of "
                                  "`save_weights_external` exports. Unset: a random key per process, so a URL dies with the process. "
                                  "Production refuses it unset")
    url_ttl_s: int = Field(default=3600, ge=60, description="Lifetime of a signed download URL in seconds")
    # The origin clients reach the server at. Unset: the request's own base URL,
    # which is wrong behind a proxy that rewrites Host.
    public_base_url: Optional[str] = Field(default=None, description="Origin to put in signed URLs, e.g. https://tinker.example.com")

    ENV = {"url_signing_key": "TINKERCLOUD_URL_SIGNING_KEY", "url_ttl_s": "TINKERCLOUD_EXTERNAL_URL_TTL_S",
           "public_base_url": "TINKERCLOUD_PUBLIC_BASE_URL"}

    @field_validator("public_base_url")
    @classmethod
    def no_trailing_slash(cls, v):
        return v.rstrip("/") if v else v


class BackendConfig(EnvConfig):
    """Backend selection and configuration."""

    backend_type: str = Field(default="miles", description=f"The training backend: {', '.join(BACKEND_CLASSES)}")
    # JSON object; keys are the backend's config fields (training/backends/<b>/config.py),
    # applied over the environment. NeMo RL passes unknown keys through as raw
    # MasterConfig overrides; every other backend rejects them at startup.
    # Held as its JSON text, so the frozen configuration holds no mutable dict; `overrides()` reads it.
    backend_overrides: str = Field(default="{}", description="Backend-specific configuration overrides, a JSON object")

    ENV = {"backend_type": "TINKERCLOUD_BACKEND", "backend_overrides": "TINKERCLOUD_BACKEND_OVERRIDES"}
    FLAGS = {"backend_type": "--backend"}

    @field_validator("backend_overrides", mode="before")
    @classmethod
    def _parse_overrides(cls, v):
        parsed = _json_setting("TINKERCLOUD_BACKEND_OVERRIDES", v)
        if not isinstance(parsed, dict):
            raise ValueError("TINKERCLOUD_BACKEND_OVERRIDES must be a JSON object")
        try:
            return json.dumps(parsed)
        except TypeError as exc:   # a value given as a Python object (a test, replace) that JSON cannot hold
            raise ValueError(f"TINKERCLOUD_BACKEND_OVERRIDES holds a value JSON cannot hold: {exc}") from exc

    def overrides(self) -> Dict[str, Any]:
        """The overrides as a new dict, the caller's own: a backend merges them into config it then edits."""
        return json.loads(self.backend_overrides)

    @field_validator("backend_type")
    @classmethod
    def validate_backend_type(cls, v):
        """Ensure backend type is supported (BACKEND_CLASSES)."""
        if v not in BACKEND_CLASSES:
            raise ValueError(f"Unsupported backend: {v!r}. Supported: {', '.join(BACKEND_CLASSES)}")
        return v


ENGINES_ENV = "TINKERCLOUD_ENGINES"


class EngineEntry(BaseModel):
    """One row of the engines table: an engine the gateway routes to, and the base models it alone serves.
    `base_models` None: every base model (allowed only in a one-engine table)."""

    model_config = ConfigDict(frozen=True)

    name: str
    backend: str
    gpus: Optional[Tuple[int, ...]] = None
    base_models: Optional[Tuple[str, ...]] = None

    @field_validator("name")
    @classmethod
    def _id_safe(cls, v):
        return valid_engine_name(v)

    @field_validator("backend")
    @classmethod
    def _known_backend(cls, v):
        if v not in BACKEND_CLASSES:
            raise ValueError(f"engine backend {v!r}: one of {', '.join(BACKEND_CLASSES)}")
        return v

    @field_validator("base_models")
    @classmethod
    def _some_base_model(cls, v):
        if v is not None and not v:
            raise ValueError("base_models lists no model: an engine with none serves no create")
        return v


class EnginesTable(BaseModel):
    """TINKERCLOUD_ENGINES: names unique, GPUs disjoint, each base model on exactly one engine."""

    model_config = ConfigDict(frozen=True)

    entries: Tuple[EngineEntry, ...]

    @model_validator(mode="after")
    def _consistent(self):
        if not self.entries:
            raise ValueError(f"{ENGINES_ENV} lists no engine")
        names = [e.name for e in self.entries]
        if len(set(names)) != len(names):
            raise ValueError(f"{ENGINES_ENV}: engine names repeat: {names}")
        gpus = [g for e in self.entries for g in (e.gpus or [])]
        if len(set(gpus)) != len(gpus):
            raise ValueError(f"{ENGINES_ENV}: a GPU is given to two engines: {gpus}")
        if len(self.entries) > 1 and any(e.base_models is None for e in self.entries):
            raise ValueError(f"{ENGINES_ENV}: with two engines or more, each names its base_models")
        seen: Dict[str, str] = {}
        for e in self.entries:
            for m in e.base_models or []:
                if m in seen:
                    raise ValueError(f"{ENGINES_ENV}: base model {m!r} is on {seen[m]!r} and {e.name!r}")
                seen[m] = e.name
        return self

    def entry(self, name: str) -> Optional[EngineEntry]:
        return next((e for e in self.entries if e.name == name), None)

    def engine_for_base_model(self, base_model: str) -> Optional[str]:
        """The engine that serves `base_model`; None when no entry lists it."""
        for e in self.entries:
            if e.base_models is None or base_model in e.base_models:
                return e.name
        return None


def one_engine(engines: Optional[EnginesTable]) -> bool:
    """Whether the deployment has one engine: an unset table, or a table of one entry."""
    return engines is None or len(engines.entries) == 1


# The gateway's control socket: the gateway listens on it, an engine registers and reports on it.
CONTROL_SOCKET_ENV = "TINKERCLOUD_CONTROL_SOCKET"


class EngineConfig(EnvConfig):
    """This process as an engine: its name, its unix socket, and the gateway it registers with.

    `python -m training` (one process, today's deployments) names the engine after the backend unless
    TINKERCLOUD_ENGINE_NAME names it; `python -m training.engine` takes `--name`.
    """

    name: Optional[str] = Field(default=None, description="engine name (lowercase letters, digits, underscores); every "
                                "request and model id carries it")
    socket: Optional[str] = Field(default=None, description="Unix socket this start serves on, set when it is bound (a fresh path per start)")
    control_socket: Optional[str] = Field(default=None, description="the gateway's control socket to register with; unset = no gateway")
    heartbeat_interval_s: float = Field(default=5.0, description="seconds between heartbeats")
    # An engine is its own Ray head (the head dies with the process and takes every actor
    # with it); the single process connects to a shared head as before.
    ray_local: bool = Field(default=False, description="Start a Ray head in-process instead of connecting")
    num_gpus: Optional[int] = Field(default=None, description="GPUs the in-process Ray head owns (default: Ray detects)")
    gpus: Optional[Tuple[int, ...]] = Field(default=None, description="GPU indices this engine states in its registration, e.g. "
                                      "0,1,2,3 (default: not stated)")
    ray_temp_dir: Optional[str] = Field(default=None, description="Ray temp dir (default: /tmp/ray-<name>)")
    # hypothesis: 20 s leaves Kubernetes' default 30 s termination grace enough for the Ray shutdown after it
    shutdown_timeout_s: float = Field(default=20.0, gt=0, description="seconds shutdown waits for the models' frees "
                                      "and the backend's close together; past it the engine exits and leaves the "
                                      "rest held")

    ENV = {"name": "TINKERCLOUD_ENGINE_NAME", "control_socket": CONTROL_SOCKET_ENV,
           "heartbeat_interval_s": "TINKERCLOUD_HEARTBEAT_INTERVAL_S",
           "shutdown_timeout_s": "TINKERCLOUD_SHUTDOWN_TIMEOUT_S"}
    FLAGS = {"name": "--name", "control_socket": "--control-socket", "heartbeat_interval_s": "--heartbeat-interval",
             "num_gpus": "--num-gpus", "gpus": "--gpus", "ray_temp_dir": "--ray-temp-dir",
             "shutdown_timeout_s": "--shutdown-timeout"}

    @field_validator("name")
    @classmethod
    def _id_safe(cls, v):
        return v if v is None else valid_engine_name(v)

    @field_validator("gpus", mode="before")
    @classmethod
    def _gpu_list(cls, v):
        if isinstance(v, str):
            try:
                return [int(g) for g in v.split(",")]
            except ValueError as exc:
                raise ValueError(f"--gpus {v!r}: comma-separated integers") from exc
        return v


class GatewayConfig(EnvConfig):
    """The gateway's control socket and its forwarder."""

    control_socket: str = Field(default="/run/tinkercloud/control.sock",
                                description="unix socket engines register and report on")
    # Engine connections per gateway worker: below the in-flight count, requests queue in the gateway.
    pool_size: Optional[int] = Field(default=None, ge=1, description="max connections to one engine, per worker; unset: "
                                     "as many as the engine socket's queue holds (somaxconn) less one, shared by the workers")
    connect_timeout_s: float = Field(default=1.0, description="Connect timeout to an engine socket")
    # Shorter than the engines' 300 s keep-alive, so the gateway retires an idle connection first.
    keepalive_s: float = Field(default=250.0, description="Idle time after which a pooled engine connection is dropped")
    client: Literal["aiohttp", "httpx"] = Field(default="aiohttp", description="engine-facing HTTP client (httpx: the measurement baseline)")
    workers: int = Field(default=1, ge=1, description="worker processes")
    # Every worker serves every engine; a registration lands on one worker and the others read it
    # from the shared registry on this period, so the hot path never touches it.
    registry_refresh_s: float = Field(default=0.5, description="How often a worker re-reads the shared engine registry")

    ENV = {"control_socket": CONTROL_SOCKET_ENV, "workers": "TINKERCLOUD_GATEWAY_WORKERS"}
    FLAGS = {"control_socket": "--control-socket", "workers": "--workers", "client": "--client", "pool_size": "--pool"}


def _default_models() -> Tuple[ModelInfo, ...]:
    return (ModelInfo(model_name="/data/models/Qwen2.5-0.5B-Instruct_torch_dist", max_context_length=512,
                      supports_lora=True, model_params=0.5),)


class TrainingConfig(EnvConfig):
    """Main training API configuration."""

    deployment: Literal["development", "production"] = Field(default=
        "development", description="`production` refuses to start with a development default: the rows that "
                                     "say 'Production refuses'")
    server: ServerConfig = Field(default_factory=ServerConfig, description="Server configuration")
    storage: StorageConfig = Field(default_factory=StorageConfig, description="Storage configuration")
    ray: RayConfig = Field(default_factory=RayConfig, description="Ray cluster configuration")
    auth: AuthConfig = Field(default_factory=AuthConfig, description="Authentication configuration")
    backend: BackendConfig = Field(default_factory=BackendConfig, description="Backend selection and configuration")
    engine: EngineConfig = Field(default_factory=EngineConfig, description="This process as an engine")
    gateway: GatewayConfig = Field(default_factory=GatewayConfig, description="Gateway process settings")
    engines: Optional[EnginesTable] = Field(default=
        None, description="The engines the gateway routes to, a JSON list of `{name, backend, gpus, base_models}`: "
                          "names unique, GPUs disjoint, each base model on one engine, every engine of two or more "
                          "naming its `base_models`. Unset: one engine of any name, serving every base model")
    external_weights: ExternalWeightsConfig = Field(default_factory=ExternalWeightsConfig,
                                                    description="Signed download URLs for external weights")
    supported_models: Tuple[ModelInfo, ...] = Field(default_factory=_default_models, description="List of supported models")
    # base_model is the client's choice, so by default no model's repository code runs
    # (utils/model_config.py: remote_code_trusted, check_remote_code).
    trust_remote_code_models: FrozenSet[str] = Field(default=
        frozenset(), description="Model ids or paths, comma-separated and matched exactly as the backend loads them, "
                                 "whose repository code transformers may import (`trust_remote_code`). A model whose "
                                 "config, tokenizer or processor config declares custom code (an `auto_map` at any "
                                 "depth) is refused unless listed. The automodel backend applies the list to its "
                                 "tokenizer loads only")
    allow_partial_batches: bool = Field(default=
        False, description="Allow forward_backward batches that are not divisible by data-parallel size")
    # The SDK heartbeats every 10 s; a session silent longer than the timeout
    # is expired and its models are freed. -1 disables the reaper.
    session_timeout_s: float = Field(default=600.0, description="Expire sessions with no heartbeat for this many seconds (-1 disables)")
    session_reap_interval_s: float = Field(default=60.0, description="How often the session reaper runs, in seconds")

    ENV = {"deployment": "TINKERCLOUD_DEPLOYMENT", "engines": ENGINES_ENV, "supported_models": "SUPPORTED_MODELS",
           "trust_remote_code_models": "TINKERCLOUD_TRUST_REMOTE_CODE_MODELS",
           "allow_partial_batches": "ALLOW_PARTIAL_BATCHES", "session_timeout_s": "SESSION_TIMEOUT_S",
           "session_reap_interval_s": "SESSION_REAP_INTERVAL_S"}

    @field_validator("engines", mode="before")
    @classmethod
    def _engines_table(cls, v):
        parsed = _json_setting(ENGINES_ENV, v)
        return {"entries": parsed} if isinstance(parsed, list) else parsed

    @field_validator("supported_models", mode="before")
    @classmethod
    def _models(cls, v):
        return _json_setting("SUPPORTED_MODELS", v)

    @field_validator("trust_remote_code_models", mode="before")
    @classmethod
    def _csv(cls, v):
        return split_csv_setting(v) if isinstance(v, str) else v

    @model_validator(mode="after")
    def _production(self):
        """Production refuses the development defaults: Ray without token auth, the dev API key, no signing key."""
        if self.deployment != "production":
            return self
        if self.ray.auth_mode != "token":
            raise ValueError(f"Production requires Ray token auth: RAY_AUTH_MODE is {self.ray.auth_mode!r}, not 'token'")
        if self.auth.uses_dev_key():
            raise ValueError("Production requires a secure API key")
        if not self.external_weights.url_signing_key:
            raise ValueError("Production requires TINKERCLOUD_URL_SIGNING_KEY")
        return self

    def one_engine(self) -> bool:
        return one_engine(self.engines)


def load_config(parser: argparse.ArgumentParser, sections: Sequence[str], argv: Optional[Sequence[str]] = None,
                environ: Optional[Mapping[str, str]] = None) -> Tuple[TrainingConfig, argparse.Namespace]:
    """The one place a process builds its configuration. Adds the flags of the named TrainingConfig `sections` to
    `parser` and parses `argv`; each setting is its flag, else its environment variable, else its default. Returns
    the configuration and the parser's other arguments (an option of the caller's own, not a setting). A value that
    fails validation, whatever its source, is a usage error: the parser prints it and exits 2."""
    for name in sections:
        section = TrainingConfig.model_fields[name].annotation
        if not (isinstance(section, type) and issubclass(section, EnvConfig)):
            raise ValueError(f"{name} is not a section of TrainingConfig")
        section.add_flags(parser, f"{name}.")
    parsed = vars(parser.parse_args(argv))
    flags = {dest: value for dest, value in parsed.items() if "." in dest}   # add_flags dests are <section>.<field>
    rest = argparse.Namespace(**{dest: value for dest, value in parsed.items() if "." not in dest})
    env = os.environ if environ is None else environ
    # the switch was ENV until POSIX sh's own ENV (the shell's startup file) made it unreadable; a deployment
    # that still names it must not start as development without a word
    if env.get("ENV") == "production" and env.get("TINKERCLOUD_DEPLOYMENT", "").strip() == "":
        parser.error("ENV=production is no longer read: set TINKERCLOUD_DEPLOYMENT=production")
    try:
        config = TrainingConfig.from_env(EnvConfig.flag_overrides(flags), env)
    except ValidationError as exc:
        # each error's field and message, never its input: an API key list the validator refused is a secret
        parser.error("; ".join(f"{'.'.join([exc.title, *map(str, e['loc'])])}: {e['msg']}" for e in exc.errors()))
    if config.auth.uses_dev_key():
        logger.warning("Using default development API key")
    if not config.external_weights.url_signing_key:   # development: a key of this process's own
        logger.warning("TINKERCLOUD_URL_SIGNING_KEY unset: signed download URLs are valid for this process only")
        config = config.replace(("external_weights", "url_signing_key"), secrets.token_hex(32))
    logger.info("Loaded configuration: log_level=%s", config.server.log_level)
    return config, rest


# The process's configuration, for the two readers that do not get it passed yet (utils/model_config.py,
# backends/miles/backend.py).
_config: Optional[TrainingConfig] = None


def get_config() -> TrainingConfig:
    """The configuration the entry point set; a process that set none has a bug."""
    if _config is None:
        raise RuntimeError("no configuration: the entry point sets it (set_config) before anything reads it")
    return _config


def set_config(config: Optional[TrainingConfig]) -> None:
    """Set the process's configuration; the entry point calls this once."""
    global _config
    _config = config
