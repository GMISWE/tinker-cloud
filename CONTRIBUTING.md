# Contributing

The items open to outside contributors are listed in #161, each with its own issue. To take one,
comment on its issue; one person works on an item at a time.

The code conventions are in [CLAUDE.md](CLAUDE.md), and they are what reviews come back to most
often. Read it before you write code.

## Before you start

If a fix needs a behaviour decision, for example what the API should answer for an input it
refuses today, ask on the issue first. It is easier to settle that before the code is written.

## What a pull request needs

- One mechanism per pull request, and the smallest change that fixes it.
- A test that fails before the change and passes after. Say in the description which test that is.
- No silent fallbacks: a value that is missing or malformed raises an error that names it.
- When a new commit changes what the pull request does, update the description too.

The description says which issue the change fixes (`Fixes #N`), what changed and why, which test
fails before and passes after, and which checks you ran.

GPU and cluster validation is done by the maintainers. If an issue says "maintainers validate",
write the change and its unit tests; they run it on hardware and report back on the pull request.

## Running the checks without a GPU

CI runs the `lint` and `tests` jobs of [.github/workflows/lint.yml](.github/workflows/lint.yml) on
every pull request. Everything below runs on a machine with no GPU, under Python 3.12. Give each
job its own environment and install it with that job's `pip install` line (the `tests` job's
includes the CPU torch index), so your results match CI. pyright in particular expects the engine
packages to be absent, as in the `lint` job. The unit tests also need `git` in `/usr/bin` or `/bin`.

### Lint and types

The Python checks of the `lint` job:

```bash
ruff check training/ tests/
pyright
scripts/check_tree.sh
```

The job also runs the shell scripts' own tests and `shellcheck`; a change to a `.sh` file needs
those too, and the `lint` job's steps list them.

`scripts/check_tree.sh` checks the tree rules and the `noqa` suppressions; its header lists the
rules and the form a suppression must take. It needs bash 4.4, GNU grep and the pinned ruff. macOS
ships bash 3.2 and BSD grep, so run it in a Linux container there.

The unit and conformance tests start Valkey, the database a server needs. On Linux x86_64 the first run downloads it;
on a Mac run `brew install valkey` first. To start a server by hand, set `TINKERCLOUD_STATE_URL` to the URL that
`scripts/lib/state_server.sh start <dir>` prints.

### Unit tests

The tests import the checkout as the `tinkercloud` package (see [tests/README.md](tests/README.md)),
so link it under that name first:

```bash
mkdir -p /tmp/ns && ln -sfn "$PWD" /tmp/ns/tinkercloud
PYTHONPATH=/tmp/ns python -m pytest tests/unit -q
```

### Conformance tests on the fake backend

The `fake` backend implements the whole backend interface with no GPU and no Ray. A change to the
routers, services, storage, the gateway or request validation can be developed against it.
`tests/conformance` starts a real server on it and drives the HTTP API through the `tinker` SDK.
Install the SDK release that `tests/conformance/test_sdk_version.py` names, then run:

```bash
NUM_GPUS=1 PYTHONPATH=/tmp/ns python -m pytest tests/conformance -q
```

`NUM_GPUS=1` gives a model create its GPU count, which a machine with no GPU cannot report.

On Apple Silicon, install [`.github/server-requirements-macos.txt`](.github/server-requirements-macos.txt)
instead of the Linux requirements file. That file points pip at the Linux CPU torch index, which
has no macOS wheels. Python 3.12:

```bash
pip install -r .github/server-requirements-macos.txt
pip install -c .github/server-requirements-macos.txt "tinker==$(cat tests/conformance/SDK_MIN)"
```
