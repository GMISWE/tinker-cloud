"""
Configuration management for the training API.

This module provides Pydantic-based configuration models following kgateway's
patterns for environment-based configuration with validation and defaults.
"""
import json
import logging
import os
import re
import secrets
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, model_validator, validator

logger = logging.getLogger(__name__)

# The key a server takes when TINKER_API_KEY is unset; production refuses to start with it.
DEV_API_KEY = "tml-dev-key"

def valid_engine_name(name: str) -> str:
    """`name` if it can live inside an id (lowercase ASCII letters, digits, underscores; not empty), else ValueError."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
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
}


def is_production() -> bool:
    """ENV=production: the settings a deployment must choose refuse their development defaults."""
    return os.getenv("ENV", "development") == "production"


def split_csv_setting(setting: str) -> FrozenSet[str]:
    """The entries a comma-separated setting names (the keys of TINKER_API_KEY, the models of
    TINKERCLOUD_TRUST_REMOTE_CODE_MODELS): each stripped, empty ones dropped."""
    return frozenset(k.strip() for k in setting.split(",") if k.strip())


class ModelInfo(BaseModel):
    """Information about a supported model."""

    model_name: str = Field(..., description="Model identifier/path")
    max_context_length: int = Field(..., description="Maximum context length")
    supports_lora: bool = Field(True, description="Whether LoRA is supported")
    model_params: Optional[float] = Field(None, description="Model size in billions")


# an engine's record directories, at METADATA_DIR in a release before engine directories (MetadataStorage)
_RECORD_DIRS = ("training_runs", "checkpoints")


class StorageConfig(BaseModel):
    """Storage configuration."""

    metadata_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("METADATA_DIR", "/data/metadata")),
        description="Base directory for metadata storage"
    )
    checkpoint_base: Path = Field(
        default_factory=lambda: Path(os.getenv("TINKERCLOUD_CHECKPOINT_BASE", "/data/checkpoints")),
        description="Root under which every model's checkpoints and native area live",
    )
    futures_db_name: str = Field(
        default="futures.db",
        description="SQLite database filename"
    )
    max_future_age_hours: int = Field(
        default=24,
        description="Maximum age for futures before cleanup"
    )

    @model_validator(mode="after")
    def _bytes_apart_from_records(self):
        # an engine start moves METADATA_DIR's record directories into its own: checkpoint bytes there would move too
        base = self.checkpoint_base.resolve()
        for name in _RECORD_DIRS:
            records = (self.metadata_dir / name).resolve()
            if base == records or records in base.parents:
                raise ValueError(f"TINKERCLOUD_CHECKPOINT_BASE {self.checkpoint_base} lies in {records}, where "
                                 f"METADATA_DIR {self.metadata_dir} keeps {name} records; give it a directory apart")
        return self

    def engine_dir(self, name: str) -> Path:
        """Engine `name`'s own state: its futures store, its training-run and checkpoint records. The
        gateway's files (`sessions.db`, `engines.db`) stay at `metadata_dir`."""
        return self.metadata_dir / "engines" / valid_engine_name(name)   # a name is a path segment

    def legacy_engine_files(self) -> List[Path]:
        """The engine files a release before `engine_dir` left at `metadata_dir` (the futures store with its WAL
        files, the training-run and checkpoint records), those that exist."""
        db = self.futures_db_name
        names = (*_RECORD_DIRS, db, f"{db}-wal", f"{db}-shm")
        return [self.metadata_dir / n for n in names if (self.metadata_dir / n).exists()]


class RayConfig(BaseModel):
    """Ray cluster configuration."""

    address: Optional[str] = Field(
        default_factory=lambda: os.getenv("RAY_ADDRESS"),
        description="Ray cluster address (RAY_ADDRESS), as ray.init takes it. The deploy's head runs no Ray Client server, so only a driver address (`auto`, `<ip>:<port>`) reaches it"
    )
    auth_mode: Optional[str] = Field(
        default_factory=lambda: os.getenv("RAY_AUTH_MODE"),
        description="RAY_AUTH_MODE as Ray reads it; `token` admits only processes holding the deployment's token"
    )
    dashboard_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("RAY_DASHBOARD_URL"),
        description="Ray dashboard URL for monitoring"
    )
    namespace: str = Field(
        default_factory=lambda: os.getenv("RAY_NAMESPACE", "default"),
        description="Ray namespace for isolation"
    )
    timeout: int = Field(
        default=30,
        description="Connection timeout in seconds"
    )
    ignore_reinit_error: bool = Field(
        default=True,
        description="Ignore Ray re-initialization errors"
    )

    @validator("auth_mode", always=True)
    def production_requires_token_auth(cls, v):
        """Production refuses to start unless this process runs Ray in token mode; the head's own
        mode is the deploy's to set."""
        if v != "token" and is_production():
            raise ValueError(f"Production requires Ray token auth: RAY_AUTH_MODE is {v!r}, not 'token'")
        return v


class ParallelismConfig(BaseModel):
    """Model parallelism configuration."""

    tensor_parallel: int = Field(
        default=1,
        description="Tensor parallelism degree",
        ge=1,
        le=8
    )
    pipeline_parallel: int = Field(
        default=1,
        description="Pipeline parallelism degree",
        ge=1,
        le=8
    )
    data_parallel: Optional[int] = Field(
        default=None,
        description="Data parallelism degree (auto-calculated if None)"
    )
    world_size: Optional[int] = Field(
        default=None,
        description="Total GPUs (auto-calculated if None)"
    )

    @validator("world_size", always=True)
    def calculate_world_size(cls, v, values):
        """Calculate world size from parallelism settings."""
        if v is None:
            tp = values.get("tensor_parallel", 1)
            pp = values.get("pipeline_parallel", 1)
            dp = values.get("data_parallel", 1) or 1
            return tp * pp * dp
        return v


class ServerConfig(BaseModel):
    """Server configuration."""

    host: str = Field(
        default_factory=lambda: os.getenv("TRAINING_HOST", "0.0.0.0"),
        description="Server host address"
    )
    port: int = Field(
        default_factory=lambda: int(os.getenv("TRAINING_PORT", "8000")),
        description="Server port"
    )
    log_level: str = Field(
        default_factory=lambda: os.getenv("KGATEWAY_LOG_LEVEL", "INFO").upper(),
        description="Logging level"
    )
    access_log: bool = Field(
        default_factory=lambda: os.getenv("KGATEWAY_ACCESS_LOG", "false").lower() == "true",
        description="Enable HTTP access logging"
    )


_HTTP_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


class AuthConfig(BaseModel):
    """Authentication configuration."""

    api_key: str = Field(
        default_factory=lambda: os.getenv("TINKER_API_KEY", DEV_API_KEY),
        description="API key for authentication"
    )
    api_key_header: str = Field(
        default="X-API-Key",
        description="Header name for API key"
    )
    enabled: bool = Field(
        default=True,
        description="Enable API key authentication"
    )

    @validator("api_key_header")
    def validate_api_key_header(cls, v):
        """An HTTP field name is a token (RFC 9110 5.1): no client can send a header named otherwise, and every
        keyed request would read as missing its key."""
        if not _HTTP_TOKEN.fullmatch(v):
            raise ValueError(f"api_key_header must be an HTTP header name, got {v!r}")
        return v

    @validator("api_key", always=True)
    def validate_api_key(cls, v):
        """Production needs a key and refuses the dev key among the keys the setting names. A key encodes as
        UTF-8, as key_matches compares it; invalid UTF-8 in the environment reads as lone surrogates, which do not."""
        keys = split_csv_setting(v)
        try:
            v.encode()
        except UnicodeEncodeError as e:
            raise ValueError("An API key must be valid UTF-8") from e
        if not keys or DEV_API_KEY in keys:
            if is_production():
                raise ValueError("Production requires a secure API key")
            logger.warning("Using default development API key")
        return v

    def parsed_keys(self) -> Tuple[Optional[FrozenSet[str]], Optional[str]]:
        """The keys a request may carry (split_csv_setting of the setting) and the one
        key an engine and the gateway send each other: the first in sorted order, None when the
        setting names none. (None, None) when auth is off."""
        if not self.enabled:
            return None, None
        keys = split_csv_setting(self.api_key)
        return keys, min(keys) if keys else None


class ExternalWeightsConfig(BaseModel):
    """Signed download URLs for external (HF-format) weights.

    The server serves the files itself (no object store); each URL carries an
    HMAC token bound to one file and an expiry (training/utils/signed_urls.py).
    """

    # Unset: a per-process random key, so URLs die with the process (fine for
    # one dev server; a restart or a second replica invalidates them). Set it
    # wherever URLs must outlive a process. Production refuses to start without it.
    url_signing_key: str = Field(
        default_factory=lambda: os.getenv("TINKERCLOUD_URL_SIGNING_KEY") or "",
        description="HMAC key for signed download URLs (TINKERCLOUD_URL_SIGNING_KEY)",
    )
    url_ttl_s: int = Field(
        default_factory=lambda: int(os.getenv("TINKERCLOUD_EXTERNAL_URL_TTL_S", "3600")),
        ge=60,
        description="Lifetime of a signed download URL in seconds (TINKERCLOUD_EXTERNAL_URL_TTL_S)",
    )
    # The origin clients reach the server at. Unset: the request's own base URL,
    # which is wrong behind a proxy that rewrites Host.
    public_base_url: Optional[str] = Field(
        default_factory=lambda: os.getenv("TINKERCLOUD_PUBLIC_BASE_URL") or None,
        description="Origin to put in signed URLs, e.g. https://tinker.example.com (TINKERCLOUD_PUBLIC_BASE_URL)",
    )

    @validator("url_signing_key", always=True)
    def key_or_random(cls, v):
        if v:
            return v
        if is_production():
            raise ValueError("Production requires TINKERCLOUD_URL_SIGNING_KEY")
        logger.warning("TINKERCLOUD_URL_SIGNING_KEY unset: signed download URLs are valid for this process only")
        return secrets.token_hex(32)

    @validator("public_base_url", always=True)
    def no_trailing_slash(cls, v):
        return v.rstrip("/") if v else v


class BackendConfig(BaseModel):
    """Backend selection and configuration."""

    backend_type: str = Field(
        default_factory=lambda: os.getenv("TINKERCLOUD_BACKEND", "miles"),
        description="Training backend; one of BACKEND_CLASSES"
    )
    # JSON object; keys are the backend's config fields (training/backends/<b>/config.py),
    # applied over the environment. NeMo RL passes unknown keys through as raw
    # MasterConfig overrides; every other backend rejects them at startup.
    backend_overrides: Dict[str, Any] = Field(
        default_factory=lambda: BackendConfig._overrides_from_env(),
        description="Backend-specific configuration overrides (TINKERCLOUD_BACKEND_OVERRIDES as JSON)"
    )

    @staticmethod
    def _overrides_from_env() -> Dict[str, Any]:
        raw = os.getenv("TINKERCLOUD_BACKEND_OVERRIDES", "").strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("TINKERCLOUD_BACKEND_OVERRIDES must be a JSON object")
        return parsed

    @validator("backend_type", always=True)
    def validate_backend_type(cls, v):
        """Ensure backend type is supported (BACKEND_CLASSES)."""
        if v not in BACKEND_CLASSES:
            raise ValueError(
                f"Unsupported backend: {v!r}. Supported: {', '.join(BACKEND_CLASSES)}"
            )
        return v


ENGINES_ENV = "TINKERCLOUD_ENGINES"


class EngineEntry(BaseModel):
    """One row of the engines table: an engine the gateway routes to, and the base models it alone serves.
    `base_models` None: every base model (allowed only in a one-engine table)."""

    name: str
    backend: str
    gpus: Optional[List[int]] = None
    base_models: Optional[List[str]] = None

    @validator("name")
    def _id_safe(cls, v):
        return valid_engine_name(v)

    @validator("backend")
    def _known_backend(cls, v):
        if v not in BACKEND_CLASSES:
            raise ValueError(f"engine backend {v!r}: one of {', '.join(BACKEND_CLASSES)}")
        return v

    @validator("base_models")
    def _some_base_model(cls, v):
        if v is not None and not v:
            raise ValueError("base_models lists no model: an engine with none serves no create")
        return v


class EnginesTable(BaseModel):
    """TINKERCLOUD_ENGINES: names unique, GPUs disjoint, each base model on exactly one engine."""

    entries: List[EngineEntry]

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


def _engines_from_env() -> Optional[EnginesTable]:
    raw = os.getenv(ENGINES_ENV, "").strip()
    if not raw:
        return None   # unset: the gateway admits one engine of any name (TrainingConfig.engines)
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{ENGINES_ENV} is not JSON: {exc}") from exc
    return EnginesTable(entries=entries)


# The gateway's control socket: the gateway listens on it, an engine registers and reports on it.
CONTROL_SOCKET_ENV = "TINKERCLOUD_CONTROL_SOCKET"


class EngineConfig(BaseModel):
    """This process as an engine: its name, its unix socket, and the gateway it registers with.

    `python -m training` (one process, today's deployments) leaves everything unset and the
    engine is named after the backend; `python -m training.engine` fills it in.
    """

    name: Optional[str] = Field(
        default_factory=lambda: os.getenv("TINKERCLOUD_ENGINE_NAME"),
        description="Engine name; every request and model id carries it"
    )
    socket: Optional[str] = Field(
        default=None,
        description="Unix socket this start serves on, set when it is bound (a fresh path per start)"
    )
    control_socket: Optional[str] = Field(
        default_factory=lambda: os.getenv(CONTROL_SOCKET_ENV),
        description="The gateway's control socket to register and report on; unset = no gateway"
    )
    heartbeat_interval_s: float = Field(
        default_factory=lambda: float(os.getenv("TINKERCLOUD_HEARTBEAT_INTERVAL_S", "5")),
        description="Seconds between heartbeats to the gateway"
    )
    # An engine is its own Ray head (the head dies with the process and takes every actor
    # with it); the single process connects to a shared head as before.
    ray_local: bool = Field(default=False, description="Start a Ray head in-process instead of connecting")
    num_gpus: Optional[int] = Field(default=None, description="GPUs the in-process head owns; unset = Ray detects")
    gpus: Optional[List[int]] = Field(default=None, description="GPU indices stated in the registration; unset = not stated")
    ray_temp_dir: Optional[str] = Field(default=None, description="Temp dir of the in-process head (one per engine)")


class GatewayConfig(BaseModel):
    """The gateway's control socket and its forwarder."""

    control_socket: str = Field(
        default_factory=lambda: os.getenv(CONTROL_SOCKET_ENV, "/run/tinkercloud/control.sock"),
        description="Unix socket engines register, heartbeat and report on"
    )
    # Engine connections per gateway worker: below the in-flight count, requests queue in the gateway.
    pool_size: int = Field(default=4096, description="Max connections to one engine")
    connect_timeout_s: float = Field(default=1.0, description="Connect timeout to an engine socket")
    # Shorter than the engines' 300 s keep-alive, so the gateway retires an idle connection first.
    keepalive_s: float = Field(default=250.0, description="Idle time after which a pooled engine connection is dropped")
    client: Literal["aiohttp", "httpx"] = Field(default="aiohttp", description="Engine-facing HTTP client (httpx: the measurement baseline)")
    workers: int = Field(
        default_factory=lambda: int(os.getenv("TINKERCLOUD_GATEWAY_WORKERS", "1")), ge=1, validate_default=True,
        description="Gateway worker processes sharing the listening sockets"
    )
    # Every worker serves every engine; a registration lands on one worker and the others read it
    # from the shared registry on this period, so the hot path never touches it.
    registry_refresh_s: float = Field(default=0.5, description="How often a worker re-reads the shared engine registry")


class TrainingConfig(BaseModel):
    """Main training API configuration."""


    server: ServerConfig = Field(
        default_factory=ServerConfig,
        description="Server configuration"
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig,
        description="Storage configuration"
    )
    ray: RayConfig = Field(
        default_factory=RayConfig,
        description="Ray cluster configuration"
    )
    auth: AuthConfig = Field(
        default_factory=AuthConfig,
        description="Authentication configuration"
    )
    backend: BackendConfig = Field(
        default_factory=BackendConfig,
        description="Backend selection and configuration"
    )
    engine: EngineConfig = Field(default_factory=EngineConfig, description="This process as an engine")
    gateway: GatewayConfig = Field(default_factory=GatewayConfig, description="Gateway process settings")
    engines: Optional[EnginesTable] = Field(
        default_factory=_engines_from_env,
        description=f"The engines the gateway routes to ({ENGINES_ENV}, a JSON list); None: the gateway admits "
                    "one engine of any name, serving every base model",
    )

    def one_engine(self) -> bool:
        return one_engine(self.engines)
    external_weights: ExternalWeightsConfig = Field(
        default_factory=ExternalWeightsConfig,
        description="Signed download URLs for external weights"
    )
    supported_models: List[ModelInfo] = Field(
        default_factory=lambda: TrainingConfig._get_default_models(),
        description="List of supported models"
    )
    # base_model is the client's choice, so by default no model's repository code runs
    # (utils/model_config.py: remote_code_trusted, check_remote_code).
    trust_remote_code_models: FrozenSet[str] = Field(
        default_factory=lambda: split_csv_setting(os.getenv("TINKERCLOUD_TRUST_REMOTE_CODE_MODELS", "")),
        description="Model ids / paths whose repository code transformers may import, matched exactly "
                    "(TINKERCLOUD_TRUST_REMOTE_CODE_MODELS, comma-separated)"
    )
    allow_partial_batches: bool = Field(
        default_factory=lambda: os.getenv("ALLOW_PARTIAL_BATCHES", "false").lower() == "true",
        description="Allow forward_backward batches that are not divisible by data-parallel size"
    )
    # The SDK heartbeats every 10 s; a session silent longer than the timeout
    # is expired and its models are freed. -1 disables the reaper.
    session_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("SESSION_TIMEOUT_S", "600")),
        description="Expire sessions with no heartbeat for this many seconds (-1 disables)"
    )
    session_reap_interval_s: float = Field(
        default_factory=lambda: float(os.getenv("SESSION_REAP_INTERVAL_S", "60")),
        description="How often the session reaper runs, in seconds"
    )

    @staticmethod
    def _get_default_models() -> List[ModelInfo]:
        """Get default supported models from environment or hardcoded defaults."""
        env_models = os.getenv("SUPPORTED_MODELS")
        if env_models:
            try:
                return [ModelInfo(**m) for m in json.loads(env_models)]
            except (json.JSONDecodeError, TypeError, ValueError) as e:
                raise ValueError(f"SUPPORTED_MODELS is not a JSON list of ModelInfo: {e}") from e

        # Default models
        return [
            ModelInfo(
                model_name="/data/models/Qwen2.5-0.5B-Instruct_torch_dist",
                max_context_length=512,
                supports_lora=True,
                model_params=0.5
            )
        ]

    @classmethod
    def from_env(cls) -> "TrainingConfig":
        """
        Create configuration from environment variables.

        Returns:
            TrainingConfig instance
        """
        config = cls()
        logger.info(f"Loaded configuration: log_level={config.server.log_level}")
        return config

    @classmethod
    def from_file(cls, file_path: Path) -> "TrainingConfig":
        """
        Load configuration from JSON or YAML file.

        Args:
            file_path: Path to configuration file

        Returns:
            TrainingConfig instance
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        with open(file_path, "r") as f:
            if file_path.suffix in [".yaml", ".yml"]:
                import yaml
                data = yaml.safe_load(f)
            else:
                data = json.load(f)

        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return self.dict(exclude_none=True)

    def save(self, file_path: Path) -> None:
        """
        Save configuration to file.

        Args:
            file_path: Path to save configuration
        """
        with open(file_path, "w") as f:
            if file_path.suffix in [".yaml", ".yml"]:
                import yaml
                yaml.dump(self.to_dict(), f, default_flow_style=False)
            else:
                json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved configuration to {file_path}")


# Global configuration instance
_config: Optional[TrainingConfig] = None


def get_config() -> TrainingConfig:
    """
    Get the global configuration instance.

    Returns:
        TrainingConfig instance
    """
    global _config
    if _config is None:
        _config = TrainingConfig.from_env()
    return _config


def set_config(config: TrainingConfig) -> None:
    """
    Set the global configuration instance.

    Args:
        config: TrainingConfig instance
    """
    global _config
    _config = config
    logger.info("Updated global configuration")
