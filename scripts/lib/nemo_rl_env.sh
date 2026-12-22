#!/usr/bin/env bash
# Bring a public NeMo RL image to one NeMo RL commit: its source, submodules and Python packages.
# Runs in the container, from setup_container.sh.
#
#   nemo_rl_env.sh <rl-dir> <repo-url> <commit>
#
# The image records what its packages were built for (tools/generate_fingerprint.py: uv.lock, pyproject.toml, the
# actors' extras, the submodules' commits). A commit with the same record needs no install. Otherwise the steps are
# those of NeMo RL's docker/Dockerfile: the driver's environment, the Ray workers' environments, Mooncake's patch.
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: $0 <rl-dir> <repo-url> <commit>" >&2; exit 1; }
rl_dir=$1 repo=$2 commit=$3
record=/opt/nemo_rl_container_fingerprint
# The workers the nemo_rl backend starts, each in an environment of its own. NeMo RL builds a missing one when a
# model is created, which takes minutes.
workers=(
  nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker
  nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker
  nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker
  nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker   # async vLLM's ranks run in it when TP > 1
)

cd "$rl_dir"
git config --global --get-all safe.directory | grep -qxF '*' || git config --global --add safe.directory '*'
git fetch -q --depth 1 "$repo" "$commit"
git checkout -qf "$commit"
git clean -qfd -- nemo_rl
git submodule sync -q --recursive
git submodule update -q --init --recursive --force --depth 1
git submodule foreach -q --recursive 'git clean -qfd'
# as the Dockerfile does: Megatron-LM ships a megatron.bridge too, and Megatron-Bridge must be the only provider
rm -rf 3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/megatron/bridge
echo "NeMo RL at $(git log -1 --format='%h %s')"

python3 tools/generate_fingerprint.py > /tmp/nemo_rl_fingerprint
if cmp -s /tmp/nemo_rl_fingerprint "$record"; then
  echo "the image's packages are this commit's"
  exit 0
fi
echo "the image's packages are another commit's; installing this one's (a long step)"
rm -f "$record"   # an install that stops half way leaves no record, so the next deploy runs it again
ray stop --force > /dev/null   # a head runs on the packages replaced below; the deploy starts another

uv_version=$(sed -n 's/^ARG UV_VERSION=//p' docker/Dockerfile | head -1)
[ -n "$uv_version" ] || { echo "ERROR: docker/Dockerfile names no UV_VERSION" >&2; exit 1; }
curl -LsSf --retry 3 "https://astral.sh/uv/$uv_version/install.sh" | env UV_INSTALL_DIR="$(dirname "$(command -v uv)")" sh
uv --version

# The Dockerfile gives TransformerEngine's build its settings (GPU architectures, jobs, optional parts) as build
# arguments, which the image's environment does not keep.
nvte_args=$(sed -n 's/^ARG \(NVTE_[A-Z_]*=.*\)/\1/p' docker/Dockerfile)
[ -n "$nvte_args" ] || { echo "ERROR: docker/Dockerfile sets no NVTE_ build argument" >&2; exit 1; }
while IFS= read -r arg; do export "${arg?}"; done <<< "$nvte_args"
# Its 8 jobs leave most of a large machine idle: one job per NVTE_BUILD_THREADS_PER_JOB cores and 4 GiB instead.
# Without these files (cgroup v1, or the host's root cgroup) the container's limits are unknown, and the 8 stay.
if [ -e /sys/fs/cgroup/cpu.max ] && [ -e /sys/fs/cgroup/memory.max ]; then
  read -r quota period < /sys/fs/cgroup/cpu.max
  [ "$quota" = max ] && cores=$(nproc) || cores=$((quota / period))
  memory=$(cat /sys/fs/cgroup/memory.max)
  [ "$memory" != max ] || memory=$(($(sed -n 's/^MemTotal: *\([0-9]*\) kB/\1/p' /proc/meminfo) * 1024))
  jobs=$((cores / NVTE_BUILD_THREADS_PER_JOB)) by_memory=$((memory / (4 << 30)))
  [ "$by_memory" -ge "$jobs" ] || jobs=$by_memory
  [ "$jobs" -ge 1 ] || jobs=1
  export NVTE_BUILD_MAX_JOBS=$jobs
fi
echo "TransformerEngine builds with $NVTE_BUILD_MAX_JOBS jobs"

# the cache sits beside the environments: uv shares files by hard links, which do not cross a filesystem
export UV_CACHE_DIR=/opt/nemo_rl_cache/uv UV_LINK_MODE=hardlink
mkdir -p "$UV_CACHE_DIR"
# DeepEP links against this file. A container with GPUs has it from the host's driver, mounted read-only, and there
# the package cannot install: dpkg fails to replace the mounted libraries.
if [ ! -e "/usr/lib/$(uname -m)-linux-gnu/libnvidia-ml.so.1" ]; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends libnvidia-ml-dev
fi
step() { local t0=$SECONDS; "$@"; echo "  $((SECONDS - t0)) s: ${*: -3}"; }
step uv sync -q --frozen --all-groups
python3 nemo_rl/distributed/actor_environments.py all > /opt/actor_venvs.tsv
torch_of() { "$1/bin/python" -c 'import importlib.metadata as m; print(m.version("torch"))'; }
wanted=()
for worker in "${workers[@]}"; do
  venv=$NEMO_RL_VENV_DIR/$worker wanted+=(! -name "$worker")
  extras=$(awk -F'\t' -v w="$worker" '$1 == w {print $3}' /opt/actor_venvs.tsv)
  [ -n "$extras" ] || { echo "ERROR: NeMo RL lists no environment for $worker" >&2; exit 1; }
  # The image's environment holds packages compiled against its torch (flash-attn alone takes about an hour), and uv
  # keeps one whose version is right. So it stays while torch does, and is built anew when torch changes. The file
  # keeps the torch they were compiled against when a sync stops after it has replaced torch.
  compiled_for=$venv/compiled_for_torch
  if [ -d "$venv" ] && [ ! -s "$compiled_for" ]; then
    torch_of "$venv" > "$compiled_for" || { echo "  $worker: an unfinished environment, built anew"; rm -rf "$venv"; }
  fi
  # shellcheck disable=SC2086  # extras is a list of options
  sync_worker() { UV_PROJECT_ENVIRONMENT=$venv step uv sync -q --frozen $extras --no-install-project; }
  sync_worker
  torch=$(torch_of "$venv")
  if [ -s "$compiled_for" ] && [ "$(cat "$compiled_for")" != "$torch" ]; then rm -rf "$venv"; sync_worker; fi
  echo "$torch" > "$compiled_for"
done
# NeMo RL takes any environment it finds here as current: the image's other ones must go
find "$NEMO_RL_VENV_DIR" -mindepth 1 -maxdepth 1 "${wanted[@]}" -exec rm -rf {} +
# UV_FROZEN: take uv.lock as it is. The default resolves it again over the network, 11m43s on 2026-12-22.
step env UV_FROZEN=1 uv run --frozen nemo_rl/utils/prefetch_venvs.py "${workers[@]}"
bash docker/install_mooncake.sh "$UV_PROJECT_ENVIRONMENT" "$NEMO_RL_VENV_DIR" "$UV_CACHE_DIR"
mv /tmp/nemo_rl_fingerprint "$record"
echo "NeMo RL packages installed in $((SECONDS / 60)) min"
