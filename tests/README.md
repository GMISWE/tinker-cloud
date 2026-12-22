# tinkercloud tests

The directory is the suite and the file name is the module under test.
Every test directory is a package, so same-named files can live in two suites.

| Suite | Needs | Runs where |
|---|---|---|
| `unit/` | the server's own imports (CPU torch for a few); Valkey (below) for the tests that start a server process | CI and the pod; bare `pytest` |
| `conformance/` | the `tinker` SDK (from PyPI) and Valkey (below); spawns a real server on the `fake` backend | CI, on the lower bound and the newest release of the declared range (below), and the pod; bare `pytest` |
| `gpu/` | 3+ GPUs (2 for the `test_torchtitan_*` files), the backend's training env; starts its own Ray | the pod, by path; every test carries the `gpu` marker |

`unit/` mirrors `training/`: `core/`, `models/`, `services/`, `storage/`,
`checkpoints/`, `proto/`, `backends/<name>/`, plus `gates/` for the gate suite's
pure layers. A test that imports `tinkercloud.training.x.y` lives at
`unit/x/test_y.py`.

`conformance/` drives the HTTP API through the real SDK (auth, model info,
loss registry, sampler routing, sampling params, checkpoints, sessions,
per-model ordering, the proto wire). It runs against `--backend fake` today;
the same assertions are the contract every backend must meet.

`conformance/test_checkpoint_search.py` uses SDK 0.39's experimental checkpoint-search API. It
saves tagged checkpoints through the SDK and searches them in both single and split server modes.
The checkpoint router's unit cases run with only the server's CPU dependencies.

## Running

A server process does not start without Valkey, the database it shares. The fixtures start one and stop it again. On
Linux x86_64 the first run downloads it; on a Mac run `brew install valkey` first. Linux arm64 has no build.

The tests import the server as the `tinkercloud` package: the checkout must be
reachable under that name (a symlink named `tinkercloud` pointing at this
directory, with its parent on `PYTHONPATH`). On the cluster:

```bash
scripts/pod_pytest.sh                                   # unit + conformance on the default pod
scripts/pod_pytest.sh tinkercloud-automodel tests/unit/backends/automodel -q
KX_TIMEOUT=1700 scripts/pod_pytest.sh tinkercloud-automodel tests/gpu -v   # server and Ray head stopped first
KX_TIMEOUT=1700 scripts/pod_pytest.sh <torchtitan pod> tests/gpu/test_torchtitan_worker.py tests/gpu/test_torchtitan_live.py -s -v   # 2 GPUs; server and Ray head stopped first
```

The script pushes the local working tree (sha-verified) to a scratch dir on
the pod and runs pytest there; the deployed `/app` is untouched. GPU suites
need the pod's server and Ray head stopped: they start their own Ray.

`unit/proto/test_sdk_round_trip.py` (the codec driven by the SDK's own converters) is
skipped unless a `tinker >= 0.25` is importable. To run the conformance suite
under an upstream SDK without touching the pod's install, put one in a scratch
target and name it in `SDK_PYTHONPATH`, which `pod_pytest.sh` prepends to the test
process's `PYTHONPATH` (each run's tree is its own directory, removed afterwards):

```bash
kubectl exec tinkercloud-nemorl -- pip install --target /tmp/sdk0392 "tinker==0.39.2"
SDK_PYTHONPATH=/tmp/sdk0392 scripts/pod_pytest.sh tinkercloud-nemorl tests/conformance -q
```

## Supported `tinker` SDK range

The server declares support for every `tinker` release from the version in `conformance/SDK_MIN` (one line, the
only place the lower bound is written) up to the newest upstream release. `conformance/test_sdk_version.py`
fails on a release below it. The `conformance` job in `.github/workflows/lint.yml` runs the suite on the lower
bound and on the newest release.

To run the suite on one release locally:

```bash
pip install --target /tmp/sdk -c .github/server-requirements.txt "tinker==0.41.0"
# Apple Silicon: -c .github/server-requirements-macos.txt (the Linux file's index has no macOS wheels)
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python NUM_GPUS=1 PYTHONPATH=/tmp/sdk:/path/to/parent-of-tinkercloud python -m pytest tests/conformance -q
```

`PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` is needed from SDK 0.40: that release's `tinker_public.proto` has
an `image_asset_pointer` chunk the copy in `training/proto` lacks, and the C protobuf runtime refuses both in one process.

When upstream publishes a release, the newest-release job runs against it on the next push. A failure there is
fixed in the server, or an issue says why it is not. Raise the lower bound in `SDK_MIN` only when the suite can no
longer judge the old release.

Tests that only skip on the pod say why in their skip reason (`-rs` lists
them): NeMo RL's converter and buffering tests need `nemo_rl` installed; the
gate replay tests need the monorepo's recorded results beside this checkout.
