# The image of `scripts/deploy_tinkercloud.sh --profile torchtitan`: TorchTitan's CI image with the packages
# TorchTitan validates release v0.4.0 with. README.md beside this file holds the two build commands.
#   CI_IMAGE  the image TorchTitan's own .ci/docker/build.sh torchtitan-ubuntu-22.04-clang12 builds at v0.4.0
ARG CI_IMAGE
FROM ${CI_IMAGE}
# TorchTitan's .github/workflows/validate_release_gpu.yml at v0.4.0 names these three (TORCH_VERSION,
# TORCHVISION_VERSION, PYTORCH_INDEX_URL). torch 2.15.0+cu130 is on PyTorch's test index only.
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.2
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/test/cu130
ARG TORCHTITAN_VERSION=0.4.0
# The CI image already holds PyPI's torch (a cu132 build, pulled in by a requirement), which satisfies
# `torch==2.15.0`: uninstall it first, as TorchTitan's .github/scripts/validate_release_gpu.sh does, and
# fail the build unless the build that is left is the index's own.
# flash-attn-3: on Hopper GPUs the model selects PyTorch's FA3 backend (torchtitan/tools/utils.py,
# get_cuda_flash_attention_impl), which imports flash_attn_interface; TorchTitan installs it with this line
# before its H100 tests (validate_release_gpu.sh, run_h100_tests).
RUN python -m pip uninstall -y torch torchvision \
 && PIP_EXTRA_INDEX_URL='' python -m pip install --no-cache-dir --pre --index-url "${PYTORCH_INDEX_URL}" \
      "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
 && python -m pip install --no-cache-dir "torchtitan==${TORCHTITAN_VERSION}" \
 && python -m pip install --no-cache-dir flash-attn-3 --extra-index-url "${PYTORCH_INDEX_URL}" \
 && python -c "import torch, torchtitan, flash_attn_interface; print(torch.__version__, torch.version.cuda, torchtitan.__version__); assert torch.__version__.endswith('+' + '${PYTORCH_INDEX_URL}'.rsplit('/', 1)[1]), torch.__version__"
# What the server runs on and the CI image lacks, but for the packages the deploy's setup installs
# at pinned versions (scripts/lib/setup_container.sh): Ray (the ranks are its actors) and the
# metadata store's packages.
# kernels: the CI image holds 0.19.1 (no requirement pins it), and its transformers 5.10.1 calls the
# interface of kernels < 0.13, so importing a model's code raises ("Either a revision or a version
# must be specified"); with 0.12.3 it imports. The last command fails the build if it does not.
RUN python -m pip install --no-cache-dir "ray==2.55.1" aiosqlite sqlalchemy \
      "kernels<0.13" \
 && python -c "import ray, aiosqlite, sqlalchemy; import transformers.models.qwen3.modeling_qwen3; import torch; assert torch.__version__.endswith('+' + '${PYTORCH_INDEX_URL}'.rsplit('/', 1)[1]), torch.__version__"
