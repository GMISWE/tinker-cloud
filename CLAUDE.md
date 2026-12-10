# Working in tinker-cloud

The training server behind the Tinker API: a FastAPI gateway and Ray actors that run one of several post-training
backends. Context for contributors, human or AI, and the things reviews most often come back to.

## Layout

- **One backend, one directory.** Code for a backend lives in `training/backends/<name>/` (`backend.py`, `builder.py`,
  `converter.py`, `config.py`); shared code under `training/backends/common/` names no backend.
- **A new backend** implements `TrainingBackend` (`training/backends/base.py`) and registers in `BackendFactory`.
- **The gateway serves on FastAPI and uvicorn;** aiohttp is only its client to the engine, over a Unix socket
  (`training/gateway/forward.py`).

## The SDK's contract

- **A shape the SDK reads is checked where the backend's result enters the server:** `validate_result` in
  `training/models/responses.py`. A backend test that asserts the exact dict pins only what its author believed.

## Resources

- **Everything a backend allocates has an owner that releases it on every path.** A `create_model` that fails after
  it built a policy, a sampler, Ray actors, placement groups or a process releases them before it raises; a failed or
  cancelled teardown still frees the GPUs; a process the server starts is reaped when it dies. Name the owner and the
  path that releases each resource.
- **A GPU-memory change is a memory claim.** An `empty_cache`, a `gc` call, an offload or a sleep added to free memory
  names the per-pass memory before and after (`pass_memory`); without it the commit says "hypothesis".

## Deploy and environment

- **A pod is deployed by `scripts/deploy_tinkercloud.sh`,** and a package missing on a pod is fixed in
  `scripts/lib/setup_container.sh`. No other script installs packages or moves a checkout, except
  `scripts/lib/setup_mac.sh` for the mac target, which has no container.

## Lint

- `scripts/check_tree.sh` runs ruff's tracked rules and `scripts/check_ast.py`; a suppression carries
  `# noqa: <rule>  (#<issue>)` and its count in `scripts/suppression_baseline.tsv`.

## Conventions for code we write

A generator writes the block below from the conventions source shared by the repositories we own; change it there.

<!-- conventions:begin -->
- **Errors are offensive.** A default or fallback stays only when the absent case is a real domain state and the
  caller can tell it from a valid result; otherwise raise. No `getattr`/`hasattr` default on our own types, no
  `except` that returns a constant, no `.get` default on a required config key, no import guard or compat shim nobody
  asked for, no `xfail` without `raises=`, and an `if`/`elif` over a closed set ends in a branch that raises.
  Validation sits at a boundary (config load, API input, deserialization) and nowhere else.
- **A comment says what the code cannot, and says it truly.** Every claim it makes about what the code does (a number,
  what is exported or returned, a cause) holds in the code; its "why" has a source (a test, a recorded experiment dated
  before the code, an upstream line) or says "hypothesis". It does not restate the line below it or narrate the edit.
  A behaviour change updates every comment, header, README row and doc row that described the old behaviour.
- **One decision lives in one place.** A constant, format, key, path or command is written once and imported; a block
  of three or more lines is not copied. When a change edits two old copies in step, it collapses them or the commit
  says why not.
- **The same thing is done the same way.** Before adding a mechanism (passing settings, starting an actor, moving a
  checkout, reporting an error, testing a script), find how the repository already does it; a second way needs a line
  in the commit saying why the first cannot serve.
- **A fix for a wrong value goes where the value is made,** after listing every place that makes or decides it;
  a fix at a reader lists every reader and branch that reads it.
- **A check that remembers state** (a dedup, "already done", "was deleted", a key or file kept for a later run)
  **answers right after every operation that erases the state:** cleanup, eviction, restart, delete.
- **Shared state has one owner.** A function does not edit an object its caller passed in and reads again; it builds
  a new one. A temporary change to process-wide state (a module global, an environment variable) is restored in
  `finally`.
- **Every behaviour change has a test that fails before it and passes after, and every new test case names the bug it
  catches:** which regression passes every other test if it is deleted. A test of model-structure code builds one
  case per layer type. A rename gets no test of its own: no case asserts that an old name is gone or a new one
  exists; the callers' imports and a grep decide that.
- **A fix for a race, flake or hang names its reproduction** with counts before and after; **a speed, size or memory
  claim names a matched measurement.** Without them the commit says "hypothesis".
- **A setting exists only if the caller can choose better than the code, and travels in its config object,** never as
  a parameter a function only passes on.
- **A new module, class or function is deep:** its interface is much smaller than what it hides. No wrapper whose
  signature is about as long as its body, no method that only forwards to another with the same signature, no split
  that callers must call in a fixed order, no parameter kept but unused.
- **A special case is defined out of existence where the semantics allow:** no branch whose result the general path
  already gives. A case that is a caller's bug still raises.
- **Names and code are obvious:** no vague name (`data`, `info`, `utils`, `tmp`, a module named for where its data
  travels); a module is named for its role or the noun it defines.
<!-- conventions:end -->
