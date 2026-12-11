#!/usr/bin/env bash
# Shared in-container setup for TinkerCloud dev environments.
# Runs INSIDE the k8s pod or docker container after /tmp/code.tar.gz is in place.
# Single source of truth so k8s and docker deployments cannot drift.
#
# PROFILE (env, default nemo_rl) cases the base-image-specific steps:
#   nemo_rl  overlay RL/nemo_rl, editable-install SDK+cookbook + extra deps.
#   miles    miles pre-installed in the image; editable-install SDK+cookbook + deps.
#   bionemo  deploy code + scripts/evo2 only; NO nemo_rl overlay, NO SDK/cookbook
#            installs (the bionemo image's deps are tightly pinned — don't perturb).
#   megatron_bridge  build the bionemo-recipes evo2_megatron recipe env
#            (megatron-bridge) so the megatron_bridge backend can import it.
#   automodel  check both vendor envs; editable-install server+SDK+cookbook and
#            the pure-Python deps into the training env /opt/venv. /opt/vllm-env
#            (the vLLM env) stays as the image ships it.
#   verl     build the verl tree's venv (vllm and fsdp extras) from the image's own
#            uv cache; the server, SDK, cookbook and deps install into it.
#   torchtitan  check that the image's python3 imports torch, torchtitan, the
#            FlashAttention-3 backend, Ray and transformers' model code; editable-install
#            server+SDK+cookbook and the pure-Python deps into that env.
set -euo pipefail
PROFILE="${PROFILE:-nemo_rl}"
# The automodel image puts /opt/venv/bin/python3 on PATH but its `pip` is the
# system interpreter's, so installs go through the interpreter.
PIP=pip
[ "$PROFILE" = automodel ] && PIP="python3 -m pip"
# The torchtitan image's env is a conda env: its python3 is first on PATH, and installs go through it.
[ "$PROFILE" = torchtitan ] && PIP="python3 -m pip"
# The verl image sets VIRTUAL_ENV to its venv, first on PATH; uv installs into it
[ "$PROFILE" = verl ] && PIP="uv pip"

cd /tmp && tar xzf code.tar.gz
mkdir -p /app /work /data/metadata /data/trajectories /data/.cache/huggingface
# Download caches on /data: a recreated container keeps the wheels it fetched
# (the default ~/.cache lives in the container's own filesystem). The verl image
# bakes its wheels into its own UV_CACHE_DIR, which uv must keep reading.
export PIP_CACHE_DIR=/data/.cache/pip
[ "$PROFILE" = verl ] || export UV_CACHE_DIR=/data/.cache/uv

# Tools the deploy's own pod-side checks call (lib/cluster.sh reads listening ports with ss).
# An image without one stops the deploy at the Ray head, after setup has passed.
command -v ss >/dev/null || { apt-get update -qq && apt-get install -y -qq iproute2 >/dev/null; }

# TinkerCloud server -> /app (run via PYTHONPATH=/app python3 -m training)
rm -rf /app/training /app/tests /app/gates /app/scripts /work/tinker_gmi /work/tinker-cookbook
mv /tmp/tinker-cloud/training /app/training
mv /tmp/tinker-cloud/tests /app/tests
[ -d /tmp/tinker-cloud/gates ] && mv /tmp/tinker-cloud/gates /app/gates
[ -d /tmp/tinker-cloud/scripts/evo2 ] && { mkdir -p /app/scripts; mv /tmp/tinker-cloud/scripts/evo2 /app/scripts/evo2; }
[ -d /tmp/tinker-cloud/scripts/automodel ] && { mkdir -p /app/scripts; mv /tmp/tinker-cloud/scripts/automodel /app/scripts/automodel; }
mkdir -p /app/scripts && mv /tmp/tinker-cloud/scripts/gates /app/scripts/gates   # always in the bundle: a missing dir is a broken bundle

if [ "$PROFILE" = automodel ]; then
  # The image's Automodel source checkout (an editable install) moves to the pinned fork commit;
  # the script's header names the three checks that fail the deploy. Not the miles block's
  # fetch of a ref: that ref moves and nothing ties it to the image the packages were built for.
  bash /app/scripts/automodel/automodel_checkout.sh /opt/Automodel /app/training/backends/automodel/docker/automodel.pin
  /opt/venv/bin/python -c 'import nemo_automodel, torch, ray, dion; print("training env OK: torch", torch.__version__, "ray", ray.__version__, "dion", dion.__file__)'
  /opt/vllm-env/bin/vllm-api-server --check
fi

if [ "$PROFILE" = bionemo ]; then
  # Faithful Evo2 env: code + evo2 helpers in place; bionemo.evo2 provides the
  # heavy stack. Skip nemo_rl overlay + SDK/cookbook (pinned-env safety).
  # NB: `import training` pulls fastapi (absent here) — verify files, not import.
  python3 -c 'import bionemo.evo2; print("bionemo.evo2 OK")'
  command -v evo2_convert_to_nemo2 >/dev/null && echo "evo2 entrypoints OK"
  test -f /app/training/backends/megatron_bridge/backend.py && echo "megatron_bridge backend OK"
  echo SETUP_DONE
  exit 0
fi

if [ "$PROFILE" = torchtitan ]; then
  python3 -c 'import torch, torchtitan, flash_attn_interface, ray; print("torchtitan", torchtitan.__version__, "torch", torch.__version__, "cuda", torch.version.cuda, "ray", ray.__version__)'
  # the tests' reference model: an image whose `kernels` package transformers cannot call fails here
  python3 -c 'import transformers.models.qwen3.modeling_qwen3'
  # the API process's packages, which the image lacks, at the versions CI tests (setup_pins_test.sh)
  $PIP install -q 'uvicorn==0.38.0' 'fastapi==0.141.1'
fi

if [ "$PROFILE" = megatron_bridge ]; then
  # cu13 recipe env: build the bionemo-recipes evo2_megatron recipe (megatron-bridge)
  # so backends/megatron_bridge/ can import megatron.bridge + evo2_classifier.
  R=/workspace/evo2_megatron
  if [ ! -d "$R/.venv" ]; then
    rm -rf "$R"; mkdir -p /workspace
    mv /tmp/bionemo-recipes/recipes/evo2_megatron "$R"
    # patch the torch-2.12 weights_only=True load bug in the savanna converter
    sed -i 's/weights_only=True, mmap=True/weights_only=False, mmap=True/' \
      "$R/src/bionemo/evo2/utils/checkpoint/savanna_to_mbridge.py" || true
    echo "building recipe env (megatron-bridge; ~15 min) ..."
    ( cd "$R" && bash .ci_build.sh ) > /data/recipe_build.log 2>&1
  else
    echo "recipe env already built ($R/.venv)"
  fi
  "$R/.venv/bin/python" -c 'import importlib.util as u; assert u.find_spec("megatron.bridge"); print("megatron.bridge OK")'
  test -f /app/training/backends/megatron_bridge/backend.py && echo "megatron_bridge backend OK"
  echo "NOTE: server not started — backend is stubs. Recipe at $R; venv $R/.venv."
  echo SETUP_DONE
  exit 0
fi

# nemo_rl overlays its worker onto the image's install (picked up at next
# create_model); miles + its stack are already baked into the miles image.
if [ "$PROFILE" = nemo_rl ]; then
  PKG=$(python3 -c 'import nemo_rl, os; print(os.path.dirname(nemo_rl.__file__))')
  cp -r /tmp/RL/nemo_rl/. "$PKG/"
  # the RL checkout's Megatron-Bridge package (PEFT carries) over the image's,
  # which every worker venv imports from source; only dev deploys bundle it
  MBSRC=/tmp/RL/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/src/megatron/bridge
  if [ -d "$MBSRC" ]; then
    MBPKG="$(dirname "$PKG")/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/src/megatron/bridge"
    [ -d "$MBPKG" ] || { echo "ERROR: the image's Megatron-Bridge is not at $MBPKG"; exit 1; }
    cp -r "$MBSRC/." "$MBPKG/"
  fi
  # the overlaid checkout must import on this image's packages (an older image's transformers
  # lacks names the checkout imports): fail the deploy here, not the first test or create_model
  python3 -c 'import nemo_rl.models.policy' \
    || { echo "ERROR: the RL checkout does not import on this image; deploy an image that matches it (IMAGE=...)"; exit 1; }
elif [ "$PROFILE" = miles ]; then
  # Overlay the GMI miles fork onto the image's editable install: the base image's
  # baked miles predates the Tinker Ray-orchestration interface (forward_backward_only,
  # apply_optimizer_step(learning_rate=), apply_optimizer_step_and_sync). Fork main is
  # the maintained branch (PR merges fix_hackathon_rebased -> main).
  MILES_REPO="${MILES_REPO:-https://github.com/GavinZhu-GMI/miles.git}"
  MILES_REF="${MILES_REF:-main}"
  MPKG=$(python3 -c 'import miles, os; print(os.path.dirname(miles.__file__))')
  MROOT=$(dirname "$MPKG")
  if git -C "$MROOT" rev-parse --git-dir >/dev/null 2>&1; then
    # miles is an editable checkout (miles image): update it via git so the
    # worktree IS the pinned ref — a bare cp leaves stale files and a dirty
    # git status that masquerades as unsaved work.
    git -C "$MROOT" fetch -q --depth 1 "$MILES_REPO" "$MILES_REF"
    git -C "$MROOT" checkout -qf FETCH_HEAD
    git -C "$MROOT" clean -qfd -- miles/
  else
    rm -rf /tmp/miles_src "$MPKG"
    git clone -q --depth 1 --branch "$MILES_REF" "$MILES_REPO" /tmp/miles_src
    cp -r /tmp/miles_src/miles "$MPKG"
  fi
  python3 -c 'import miles; print("miles fork overlaid OK ('"$MILES_REF"')")'
elif [ "$PROFILE" = verl ]; then
  # verl itself is the image's tree, unchanged; --frozen keeps the image's lock, and
  # --inexact keeps what an earlier setup installed beside it (the server, SDK, deps)
  ( cd /workspace/verl && git log -1 --format='verl tree %h %ad %s' --date=short \
    && uv sync -q --frozen --inexact --all-packages --extra vllm --extra fsdp )
  [ "$(command -v python3)" = "$VIRTUAL_ENV/bin/python3" ] \
    || { echo "ERROR: python3 is $(command -v python3), not $VIRTUAL_ENV's"; exit 1; }
  python3 -c 'import verl.workers.engine_workers_tinker' \
    || { echo "ERROR: the image's verl does not import verl.workers.engine_workers_tinker, which the backend binds to"; exit 1; }
fi

# server editable install: Ray workers import training.* by module path
# (e.g. nemo_rl losses), and PYTHONPATH=/app does not reach them (BUG-015)
[ -f /tmp/tinker-cloud/pyproject.toml ] && cp /tmp/tinker-cloud/pyproject.toml /app/pyproject.toml
[ -f /app/pyproject.toml ] && $PIP install -e /app --no-deps -q

# SDK + cookbook editable installs
mv /tmp/tinker_gmi /work/tinker_gmi
mv /tmp/tinker-cookbook /work/tinker-cookbook
$PIP install -e /work/tinker_gmi --no-deps -q
# dev-mode bundles may lack .git -> setuptools-scm needs a pretend version
SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION:-0.1.0} \
  $PIP install -e /work/tinker-cookbook --no-deps -q

# deps missing from the base image that --no-deps skips
# (distro/pyqwest/orjson/zstandard/protobuf/click/sniffio: SDK >= 0.25 — proto
#  wire, zstd request bodies, pyqwest transport; orjson also the server's
#  response encoder; chz/termcolor/blobfile/tiktoken/pyrage/tml-renderers: cookbook; sympy/
#  pylatexenc/math-verify: math_rl recipe extras; pytest-timeout: the suites'
#  per-test limit, pyproject [tool.pytest.ini_options]; aiohttp: the gateway's client to the engine, the
#  version .github/server-requirements.txt pins, which the bundle does not carry; the automodel image ships
#  3.14.3 and the verl image 3.14.1, which the advisories aiohttp 3.14.4's release notes list affect; nemo_rl
#  and miles not read). All pure Python or
#  self-contained wheels: none pulls torch, transformers or numpy along.
$PIP install -q distro pyqwest orjson 'zstandard>=0.24' 'protobuf>=4.21' click \
  chz termcolor blobfile tiktoken cloudpickle rich anyio \
  'httpx[http2]' sympy pylatexenc math-verify pytest-timeout \
  sniffio 'pyrage>=1.4.0' 'tml-renderers>=0.4.0' 'aiohttp==3.14.5'
# every requirement the SDK and the cookbook declare is installed; names only,
# the image pins its own versions. A new upstream dependency stops setup here,
# named, instead of as an import traceback later.
python3 - <<'PY'
import importlib.metadata as md
import sys

from packaging.requirements import Requirement

missing = []
for dist in ("tinker", "tinker-cookbook"):
    for spec in md.requires(dist) or []:   # None: a distribution that declares nothing
        req = Requirement(spec)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue   # an extra's or another platform's requirement
        try:
            md.version(req.name)
        except md.PackageNotFoundError:
            missing.append(f"{dist} needs {req.name}")
if missing:
    sys.exit("setup_container: add these to the install above:\n  " + "\n  ".join(missing))
print("SDK and cookbook requirements present")
PY

# NeMo RL's non-colocated refit (NEMORL_COLOCATED=0) builds its NCCL group
# through nccl4py inside the vLLM and policy worker venvs. Images before
# v0.7.0 lack it; v0.7.0 ships nccl4py 0.2.0 in every /opt/ray_venvs venv
# (importlib.metadata on nvcr.io/nvidia/nemo-rl:v0.7.0, 2026-11-07), which an
# install here would downgrade. With TP > 1 vLLM's Ray executor spawns the TP ranks
# from the sync worker's venv.
if [ "$PROFILE" = nemo_rl ]; then
  UV=$(command -v uv || echo /root/.local/bin/uv)
  for w in nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker \
           nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker \
           nemo_rl.models.policy.workers.dtensor_policy_worker_v2.DTensorPolicyWorkerV2 \
           nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker; do
    V=/opt/ray_venvs/$w/bin/python
    [ -x "$V" ] || continue
    "$V" -c 'import importlib.metadata as m; m.version("nccl4py")' 2>/dev/null || "$UV" pip install --python "$V" -q 'nccl4py==0.1.1'
  done
fi

case "$PROFILE" in miles) RUNTIME=miles ;; automodel) RUNTIME=nemo_automodel ;; verl) RUNTIME=verl ;; torchtitan) RUNTIME=torchtitan ;; *) RUNTIME=nemo_rl ;; esac
python3 -c "import tinker, tinker_cookbook, $RUNTIME; print('imports OK')"
PYTHONPATH=/app python3 -c 'import training; print("training OK")'
echo SETUP_DONE
