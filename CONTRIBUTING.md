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
every pull request. Everything below runs on a machine with no GPU, under Python 3.12. Install the
packages with the `pip install` lines of that workflow, CPU torch index included, so your results
match CI. The unit tests also need `git` on the `PATH`.

### Lint and types

The Python checks of the `lint` job:

```bash
ruff check training/ tests/
pyright
scripts/check_tree.sh
```

The job also runs the shell scripts' own tests and `shellcheck`; a change to a `.sh` file needs
those too, and the `lint` job's steps list them.

`scripts/check_tree.sh` checks the rules ruff cannot see; its header lists them, with the form a
`noqa` suppression must take. It needs bash 4 and GNU grep. macOS ships bash 3.2 and BSD grep, so run it in a Linux container there.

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
