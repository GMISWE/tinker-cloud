# `training/` — the TinkerCloud server

FastAPI implementation of the Tinker training API over pluggable backends. One
server process serves one backend, chosen at startup; clients never change.

```
tinker SDK ──HTTP──▶ gateway/ ──unix socket──▶ engine: routers/ ──▶ services/ ──▶ backends/<backend>/ ──▶ Ray actors (GPUs)
                     sessions, samplers,                 │              │
                     health; forwards the rest      models/ (pydantic)  core/ (TaskManager, ordering, loss registry, validators)
                                                                        storage/ (futures, checkpoint metadata)
```

`python -m training` runs the gateway and one engine in one process. The split form is `python -m training.gateway`
plus one `python -m training.engine` per engine; `TINKERCLOUD_ENGINES` tells the gateway which engine serves which
base model.

## Layout

| Path | Role |
|---|---|
| `api.py` | `create_app(config)`: wires storage, the selected backend, services and routers onto `app.state`; startup/shutdown hooks (Ray init, session reaper, model teardown). The entry points load the configuration and call it. |
| `__main__.py` | CLI: `python -m training [--backend B] [--host H] [--port P]`: the gateway and one engine in one process. |
| `gateway/` | The SDK's HTTP face: answers the session, sampler and health routes, forwards every other request to an engine over its unix socket, and takes engine registrations on a control socket. Answers every read of training runs and checkpoints itself, from the state server (`records.py`, `record_routes.py`). Imports no backend, Ray or torch. |
| `engine/` | One engine: the routers below on a unix socket, its own Ray head when the backend needs Ray, registered with the gateway. |
| `env_config.py` | `EnvConfig`: a typed config model whose fields take a CLI flag, else an environment variable, else a default. |
| `config.py` | `TrainingConfig` (server, storage, Ray, auth, backend selection, engine, gateway), an `EnvConfig`; `load_config` builds it once per process. |
| `state/` | The state server (Valkey at `TINKERCLOUD_STATE_URL`): the check that stops an entry point when none answers; `records`, which holds the training runs and checkpoints; `sessions`, which holds the sessions, samplers, models and pending deletions of every gateway worker; `json_records`, the import of the files an earlier release kept them in. |
| `settings_doc.py` | Renders the settings tables of `docs/configuration.md` from the config models. |
| `routers/` | The engine's HTTP handlers, one module per area: `training`, `models`, `sampling`, `checkpoints`, `futures`, `health`; `body_encoding` decodes a zstd request body. |
| `services/` | Backend-agnostic orchestration: `model_service`, `training_service`, `sampling_service`, `checkpoint_service`, `ordering` (per-model program order and barriers). |
| `backends/` | `base.py` ABCs (`TrainingBackend`, `ArgumentBuilder`, `DataConverter`), `factory.py` (`SUPPORTED_BACKENDS`), one package per backend: `miles/`, `nemo_rl/`, `verl/`, `automodel/`, `megatron_bridge/`, `torchtitan/`, `mlx/`, `fake/` (deterministic CPU backend for the protocol suite). |
| `core/` | Backend-agnostic: `task_manager` (async futures + result validation), `loss_registry` (`loss_fn` / `loss_fn_config`), `validators`, `dependencies`. |
| `models/` | Pydantic request and response models; `responses.RESULT_MODELS` is what every async result is validated against. |
| `storage/` | `FuturesStorage` (SQLite, seq_id idempotency), `SampleFutureStore`, `EngineDir` (an engine's own state directory). |
| `checkpoints/` | `store`: where each checkpoint lives and what happened to each save (`CheckpointReader` for the gateway, `CheckpointStore` for the engine that writes it); `interchange`: the PEFT adapter saved next to each backend's native checkpoint. |
| `proto/` | Protobuf request and response bodies. |
| `utils/` | Auth, id/helpers, answers the gateway and an engine give alike (`refusals.py`), backend-agnostic model helpers (`model_config.py`). |
| `test_data/` | The Miles boot-time fallback dataset (see its README). |

Adding a backend: `backends/<name>/{backend,builder,converter,config}.py`,
register in `config.BACKEND_CLASSES`. Nothing under `core/`, `services/` or
`utils/` may import from a backend package.

## Endpoints

Async operations return `{request_id}`; retrieve with `POST /api/v1/retrieve_future/{request_id}`
(200 result, 408 still running, 400 failed). Every async result is validated
against its response model before it is stored.

A model whose backend can no longer vouch for its state is failed (`core/model_state.py`): a request it
had accepted resolves at `retrieve_future` as 200 `{"error", "category": "server"}`, Tinker's
`RequestFailedResponse`, which the SDK raises without sending the request again; a request submitted
afterwards is refused with 410. `unload_model` and `delete_model` run on it; `get_info` and `get_tokenizer`,
which read the registry only, still answer.

| Area | Endpoints |
|---|---|
| Sessions | `POST create_session`, `POST session_heartbeat`, `GET sessions`, `GET sessions/{id}`, `POST create_sampling_session`, `GET samplers/{id}` |
| Models | `POST create_model` (async), `POST get_info`, `GET get_tokenizer`, `POST unload_model` (async), `POST delete_model`, `GET training_runs` (paged, newest first; one project, `default`: another `project_id` is 404), `GET training_runs/{model_id}` (both report each run's newest loadable training and sampler checkpoint) |
| Training | `POST forward` / `forward_backward` / `optim_step` (async; per-model program order, `seq_id` retries idempotent) |
| Checkpoints | `POST save_weights`, `POST save_weights_for_sampler`, `POST load_weights` (first request only), `POST weights_info`, `GET training_runs/{id}/checkpoints`, `GET checkpoints` (every run's, paged), `PUT training_runs/{id}/checkpoints/{kind}/{ckpt}/ttl` (set or clear expiry; the background sweep deletes expired checkpoints), `DELETE training_runs/{id}/checkpoints/{weights\|sampler_weights\|external_weights}/{ckpt}` (204 once the record is gone; the files go seconds later), `POST save_weights_external`, `GET training_runs/{id}/checkpoints/external_weights/{name}/external_weights_urls`, `GET external_weights/{id}/{name}/{file}?exp&sig` (signed, no API key) |
| Sampling | `POST create_sampling_client`, `POST sample`, `POST asample` (async) — a request resolves strictly to its sampler's model; bare `base_model` sampling is 400 |
| Ops | `GET /health`, `GET get_server_capabilities`, `POST cleanup_futures`, `POST telemetry` |

All under `/api/v1/` except `/health`. Every route but `/health` and `telemetry`
requires the API key in the header `auth.api_key_header` names (default `X-API-Key`). `/health` answers without it, but its `model_ids` and `model_created_at`
(model id → when the engine accepted its create) are null unless the caller sent a valid API key.

## Running

```bash
export TINKERCLOUD_STATE_URL=$(scripts/lib/state_server.sh start /tmp/tc-state)   # the state server (Valkey); no process starts without it
python -m training --backend nemo_rl            # CLI (flag > TINKERCLOUD_BACKEND > miles)
TINKERCLOUD_BACKEND=miles python -m training --host 0.0.0.0 --port 8000
python -m training --backend fake --port 8001   # no Ray, no GPU: the protocol suite's server
```

Programmatic: as the entry points do, `config, _ = load_config(parser, sections, argv)`, then `set_config(config)`
and `create_app(config)`; `create_app` refuses a configuration without a URL signing key.

## Configuration

The settings, the server's and each backend's: `docs/configuration.md`, its tables generated from the config models.

## Backend contract in one paragraph

`forward_backward` runs on the GPU immediately and returns per-sample logprobs
and the loss; on NeMo RL the first one of a step opens the step on the workers
and `optim_step` closes it (NeMo RL's split train API). Each returns one logprob
per target token.
`optim_step`, saves, `load_weights` and `unload_model` are barriers in the
per-model order; passes may overlap.

## Tests

`tests/unit/` and `tests/conformance/` (the SDK against a live `fake`-backend
server) need no GPU; `scripts/pod_pytest.sh` runs them on a cluster pod against
your working tree. See `tests/README.md`.
