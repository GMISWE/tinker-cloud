#!/usr/bin/env bash
# Setup of a TinkerCloud dev environment on an Apple Silicon Mac. Runs ON the Mac, after the deploy copied
# /tmp/code.tar.gz. No container: the environment is a uv venv, and everything lives under one directory.
#
#   MAC_DIR=<dir> bash setup_mac.sh          build or update the environment
#   MAC_DIR=<dir> bash setup_mac.sh check    only say whether this host can hold one, and start its state server
#
#   <dir>/tinker-cloud  the server tree (run as `PYTHONPATH=<dir>/tinker-cloud python -m training`)
#   <dir>/tinker_gmi, <dir>/tinker-cookbook   the SDK and the cookbook, installed editable
#   <dir>/.venv         Python 3.12: .github/server-requirements-macos.txt (the server's packages and MLX),
#                       then the SDK's and the cookbook's requirements under that file's pins
#   <dir>/data          metadata/ and checkpoints/, for METADATA_DIR and TINKERCLOUD_CHECKPOINT_BASE; state/, the state server's
set -euo pipefail
dir=${MAC_DIR:?setup_mac.sh needs MAC_DIR, the directory the environment lives in}
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "ERROR: setup_mac.sh runs on an Apple Silicon Mac; this host is $(uname -sm)"; exit 1; }
# a non-interactive ssh shell's PATH lacks the places uv installs to: its own installer's and Homebrew's
PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
command -v uv > /dev/null || { echo "ERROR: no uv on this Mac; install it (https://docs.astral.sh/uv/)"; exit 1; }
# the deploy's health probe runs python3 on this Mac; without the command line tools /usr/bin/python3 is a stub that fails
python3 -c '' 2> /dev/null || { echo "ERROR: no working python3 on this Mac (xcode-select --install)"; exit 1; }
# the state server, started by the bundle's own script before the old API server stops; it names what is missing
mkdir -p "$dir" && (cd "$dir" && tar xzOf /tmp/code.tar.gz tinker-cloud/scripts/lib/state_server.sh | bash -s start data/state > /dev/null)
[ "${1:-}" != check ] || exit 0

mkdir -p "$dir/data/metadata" "$dir/data/checkpoints"
rm -rf "$dir/tinker-cloud" "$dir/tinker_gmi" "$dir/tinker-cookbook"
tar xzf /tmp/code.tar.gz -C "$dir" tinker-cloud tinker_gmi tinker-cookbook

uv venv -q --allow-existing --python 3.12 "$dir/.venv"
py=$dir/.venv/bin/python
requirements=$dir/tinker-cloud/.github/server-requirements-macos.txt
uv pip install -q --python "$py" -r "$requirements"
# the SDK and the cookbook with their own requirements, under the server's pins
# the bundle carries no .git, and setuptools-scm then needs a pretend version
SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION:-0.1.0} \
  uv pip install -q --python "$py" -c "$requirements" -e "$dir/tinker_gmi" -e "$dir/tinker-cookbook"

PYTHONPATH=$dir/tinker-cloud "$py" - <<'PY'
import mlx.core as mx
import mlx_lm
import tinker
import tinker_cookbook
import torch
import training

x = mx.random.normal((512, 512))
mx.eval(x @ x)   # one matmul on the default device, which is the GPU on Apple Silicon
print("mlx", mx.__version__, "device", mx.default_device(), "mlx-lm", mlx_lm.__version__,
      "torch", torch.__version__, "tinker", tinker.__version__)
PY
echo SETUP_DONE
