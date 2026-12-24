#!/usr/bin/env bash
# Cases for scripts/lib/nemo_rl_env.sh: which Python environments an install keeps, builds and removes. The script runs
# with its absolute paths moved into a temporary directory and stubs for git, uv, python3, curl and apt-get; an
# environment here is a directory whose bin/python prints the torch version it was made with. One line per case,
# `ok <case>` or `not ok <case>`; exit 1 if any is not ok.
#
#   scripts/lib/nemo_rl_env_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
W=nemo_rl.models.policy.workers automodel=$W.automodel_policy_worker.AutomodelPolicyWorker
vllm=nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker
mkdir -p "$T/bin" "$T/tmp" "$T/rl/docker" "$T/cgroup"
sed -e "s#/tmp/#$T/tmp/#g; s#/opt/#$T/opt/#g; s#/usr/lib/#$T/usr/lib/#g; s#/sys/fs/cgroup/#$T/cgroup/#g" "$here/nemo_rl_env.sh" > "$T/env.sh"
cat > "$T/rl/docker/Dockerfile" <<'D'
ARG UV_VERSION=1.2.3
ARG NVTE_BUILD_MAX_JOBS=8
ARG NVTE_BUILD_THREADS_PER_JOB=2
ARG NVTE_CUDA_ARCHS=90;100
D
# shellcheck disable=SC2016  # CALLS is the stub's
echo 'echo mooncake >> "$CALLS"' > "$T/rl/docker/install_mooncake.sh"
for name in git curl ray; do printf '#!/bin/sh\n' > "$T/bin/$name"; done
# shellcheck disable=SC2016  # CALLS is the stub's
printf '#!/bin/sh\necho "apt-get $*" >> "$CALLS"\n' > "$T/bin/apt-get"
cat > "$T/bin/python3" <<'P'
#!/usr/bin/env bash
case "$1" in
  *generate_fingerprint.py) echo "$COMMIT_PACKAGES" ;;
  *actor_environments.py) for w in $LISTED; do printf '%s\tdeps\t--extra x\n' "$w"; done ;;
esac
P
cat > "$T/bin/uv" <<'U'
#!/usr/bin/env bash
case "$1" in
  sync)
    [ -z "${FAIL_SYNC:-}" ] || exit 1
    echo "sync ${UV_PROJECT_ENVIRONMENT##*.} archs=$NVTE_CUDA_ARCHS jobs=$NVTE_BUILD_MAX_JOBS" >> "$CALLS"
    mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
    body="echo $LOCK_TORCH"
    [ -z "${NO_TORCH:-}" ] || case $UV_PROJECT_ENVIRONMENT in *"$NO_TORCH") body="exit 1" ;; esac
    printf '#!/bin/sh\n%s\n' "$body" > "$UV_PROJECT_ENVIRONMENT/bin/python"
    chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
    [ -z "${FAIL_AFTER_TORCH:-}" ] || case $UV_PROJECT_ENVIRONMENT in *"$FAIL_AFTER_TORCH") exit 1 ;; esac ;;
  run) echo "prefetch frozen=${UV_FROZEN:-no}" >> "$CALLS" ;;
esac
U
chmod +x "$T/bin/"*
workers=$(sed -n '/^workers=(/,/^)/p' "$here/nemo_rl_env.sh" | grep -oE 'nemo_rl\.[A-Za-z_.]+')
# image <torch>: the state an image leaves: an environment for the automodel worker and one for a worker of no use here
image() {
  rm -rf "$T/opt"; mkdir -p "$T/opt"; : > "$T/calls"; echo image-packages > "$T/opt/nemo_rl_container_fingerprint"
  for w in "$automodel" nemo_rl.Unused; do
    mkdir -p "$T/opt/ray_venvs/$w/bin"; printf '#!/bin/sh\necho %s\n' "$1" > "$T/opt/ray_venvs/$w/bin/python"
    chmod +x "$T/opt/ray_venvs/$w/bin/python"; touch "$T/opt/ray_venvs/$w/compiled"
  done
}
run() {  # [VAR=value...]
  env PATH="$T/bin:$PATH" CALLS="$T/calls" NEMO_RL_VENV_DIR="$T/opt/ray_venvs" UV_PROJECT_ENVIRONMENT="$T/opt/driver" \
    LOCK_TORCH=2.13 COMMIT_PACKAGES=commit-packages LISTED="$workers" "$@" bash "$T/env.sh" "$T/rl" url commit > "$T/out" 2>&1
}
cgroup() { echo "$1" > "$T/cgroup/cpu.max"; echo "$2" > "$T/cgroup/memory.max"; }
has() { [ -e "$T/opt/ray_venvs/$1" ] && echo yes || echo no; }
cgroup "4800000 100000" $((256 << 30))

image 2.13; run COMMIT_PACKAGES=image-packages
case_is "an image built for the commit's packages installs nothing" "0 " "$? $(cat "$T/calls")"

image 2.13; run; rc=$?
case_is "another commit's packages are installed" 0 $rc
case_is "  for each worker of the list" "$(wc -w <<< "$workers")" "$(find "$T/opt/ray_venvs" -mindepth 1 -maxdepth 1 | wc -l)"
# NeMo RL takes an environment it finds as current: the image's old packages would run
case_is "  and the environment of a worker not on it is removed" no "$(has nemo_rl.Unused)"
# building flash-attn again takes about an hour
case_is "  what the image compiled stays while torch does" yes "$(has "$automodel/compiled")"
case_is "  uv.lock is not resolved again" 1 "$(grep -c 'prefetch frozen=1' "$T/calls")"
# 2026-12-22: without them TransformerEngine was built for seven GPU architectures
case_is "  the Dockerfile's build settings reach the build" 0 "$(grep '^sync' "$T/calls" | grep -vc 'archs=90;100')"
case_is "  with a job for every two cores" 0 "$(grep '^sync' "$T/calls" | grep -vc 'jobs=24$')"
: > "$T/calls"; run
case_is "a second run installs nothing" "0 " "$? $(cat "$T/calls")"

image 2.11; run
case_is "a new torch discards what was compiled against the old one" "no yes" "$(has "$automodel/compiled") $(has "$automodel")"
case_is "  and an environment made in this run is not made twice" 1 "$(grep -c "sync ${vllm##*.} " "$T/calls")"

image 2.13; run FAIL_SYNC=1; rc=$?
case_is "an install that fails says so" 1 $rc
: > "$T/calls"; run
case_is "  and the next run installs again" yes "$([ -s "$T/calls" ] && echo yes || echo no)"
# the packages are half another commit's by then, so the image's record holds no longer
image 2.13; run FAIL_SYNC=1; : > "$T/calls"; run COMMIT_PACKAGES=image-packages
case_is "  also when that run is for the commit the image was built for" yes "$([ -s "$T/calls" ] && echo yes || echo no)"

# uv installs torch before it builds what compiles against it
image 2.11; run FAIL_AFTER_TORCH="$automodel"; rc=$?; run
case_is "a sync that stops after it replaced torch still discards the old builds" "1 no" "$rc $(has "$automodel/compiled")"
image 2.13; rm -rf "$T/opt/ray_venvs/"*; run FAIL_AFTER_TORCH="$automodel" NO_TORCH="$automodel"; rc=$?; run
case_is "an environment left without torch does not stop the next run" "1 0" "$rc $?"

image 2.13; run LISTED="$vllm"; rc=$?
case_is "a worker NeMo RL does not list stops the install" "1 1" "$rc $(grep -c 'ERROR: NeMo RL lists no environment' "$T/out")"

cgroup "4800000 100000" $((16 << 30)); image 2.13; run
case_is "a small memory limits the jobs" 0 "$(grep '^sync' "$T/calls" | grep -vc 'jobs=4$')"
cgroup "max 100000" max; image 2.13; run
case_is "a container without limits installs" 0 $?
rm "$T/cgroup/"*; image 2.13; run; rc=$?
case_is "a container whose limits cannot be read keeps the Dockerfile's jobs" "0 0" "$rc $(grep '^sync' "$T/calls" | grep -vc 'jobs=8$')"

# 2026-12-22: on a pod with GPUs dpkg could not replace the driver's mounted libraries, and the deploy failed
lib=$T/usr/lib/$(uname -m)-linux-gnu; mkdir -p "$lib"
image 2.13; run; case_is "a container without the driver's NVML installs it" 1 "$(grep -c 'install.* libnvidia-ml-dev' "$T/calls")"
touch "$lib/libnvidia-ml.so.1"; image 2.13; run
case_is "  and one that has it installs no driver package" "0 0" "$? $(grep -c apt-get "$T/calls")"

# an RL commit from before the files the install reads: the setup failed on it after the server had stopped
mono=$T/mono; mkdir -p "$mono/tinker-cloud" "$mono/RL/nemo_rl" "$T/kubectl"
cp -r "$here/../../"{scripts,training,tests,gates,pyproject.toml} "$mono/tinker-cloud/"
mkdir -p "$mono"/{tinker_gmi/src,tinker-cookbook/tinker_cookbook} "$mono/RL/3rdparty/Megatron-LM/megatron"
touch "$mono"/{tinker_gmi,tinker-cookbook}/{pyproject.toml,README.md} "$mono/RL/nemo_rl/__init__.py"
rl_commit() { git -C "$mono/RL" add -A && git -C "$mono/RL" -c user.name=t -c user.email=t@t commit -qm c; }
git init -q "$mono/RL" && rl_commit
cat > "$T/kubectl/kubectl" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CALLS"
case "$*" in
  *capabilities.add*) printf '["SYS_PTRACE"]' ;;
  *"/tmp/tinkercloud_setup[.]run"*) echo no ;;
esac
STUB
chmod +x "$T/kubectl/kubectl"
redeploy() {  # prints whether the deploy went on to stop the server
  : > "$T/calls"
  env -i USER=u PATH="$T/kubectl:$PATH" HOME="$T" CALLS="$T/calls" KUBECONFIG=/k NS=ns DEFAULT_NODE=n POD=p \
    timeout 60 bash "$mono/tinker-cloud/scripts/deploy_tinkercloud.sh" --profile nemo_rl --code-only > "$T/out" 2>&1
  grep -qF -- "$server_stop" "$T/calls" && echo stopped || echo kept
}
server_stop=$(KUBECONFIG=/k NS=ns DEFAULT_NODE=n bash -c '. "$1/cluster.sh"; printf %s "$SERVER_STOP"' _ "$here")
case_is "a deploy of an RL commit the install cannot serve leaves the server" "kept 1" \
  "$(redeploy) $(grep -c '^ERROR: RL commit .* has no docker/install_mooncake.sh' "$T/out")"
mkdir "$mono/RL/docker"; touch "$mono/RL/docker/install_mooncake.sh"; rl_commit
# with the old layout the setup ends with two providers of megatron.bridge
case_is "  and of one without the Megatron-LM submodule leaves it" "kept 1" \
  "$(redeploy) $(grep -c '^ERROR: RL commit .* has no 3rdparty/Megatron-LM submodule' "$T/out")"
mlm=$mono/RL/3rdparty/Megatron-LM
mlm_commit() { git -C "$mlm" -c user.name=t -c user.email=t@t commit -q --allow-empty -m c; }
git init -q "$mlm" && mlm_commit && rl_commit 2> /dev/null
case_is "  and of one that it can stops it" "stopped 0" "$(redeploy) $(grep -c 'has no docker/install_mooncake.sh' "$T/out")"
mlm_commit
case_is "a dev deploy whose Megatron-LM is at another commit than the pin leaves the server" "kept 1" \
  "$(redeploy) $(grep -c '^ERROR: RL/3rdparty/Megatron-LM is not at' "$T/out")"
exit "$fails"
