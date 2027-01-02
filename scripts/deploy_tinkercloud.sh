#!/usr/bin/env bash
# One-key deploy of a TinkerCloud dev environment (k8s pod, docker container, Slurm job or a Mac).
#
#   deploy_tinkercloud.sh [--profile nemo_rl|megatron_bridge|miles|automodel|verl|torchtitan|mlx] \
#                         [--source dev|git] [--target k8s|docker|slurm|mac] [--code-only]
#
# Profiles (cased by BASE IMAGE — the images ship incompatible stacks)
#   nemo_rl  (default) NeMo RL server backend. Image nvcr.io/nvidia/nemo-rl:*, brought to the RL checkout's
#            commit by lib/nemo_rl_env.sh: a new pod installs that commit's packages, a later deploy
#            finds them. The commit must be in RL_REPO. Overlays RL/nemo_rl, starts a Ray head + `python3 -m training`
#            (TINKERCLOUD_BACKEND=nemo_rl), health-checks the API port (API_PORT). GPUS=4.
#   megatron_bridge  cu13 recipe env (feature 004 P5, the FAITHFUL Evo2 classifier).
#            Image nvcr.io/nvidia/pytorch:26.04-py3. Builds the bionemo-recipes
#            evo2_megatron recipe (megatron-bridge v0.4.1) so the megatron_bridge
#            backend can import megatron.bridge + evo2_classifier. Env only until
#            that backend lands (stubs today). GPUS=2.
#   miles    Miles/Slime backend. Image is the private GMI GAR build of
#            github.com/GavinZhu-GMI/miles (miles + Megatron/SGLang/TE pre-installed);
#            overlays only the server code, starts Ray head + `python3 -m training`
#            (TINKERCLOUD_BACKEND=miles), health-checks the API port (API_PORT). GPUS=4.
#            Needs a pull secret for the private image: IMAGE_PULL_SECRET (default
#            gcp-secret) must exist in namespace $NS.
#   automodel  Automodel backend env (specs/027). Image built from
#            training/backends/automodel/docker: nemo-automodel training env in /opt/venv plus the
#            NGC vLLM env in /opt/vllm-env (the backend starts it per base model).
#            Private registry image (pull secret gar-secret). Installs the server,
#            SDK and cookbook into /opt/venv, starts Ray head + `python3 -m training`
#            (TINKERCLOUD_BACKEND=automodel), health-checks the API port (API_PORT). GPUS=4.
#            The backend's required knobs default here and are overridable:
#            AUTOMODEL_TRAIN_GPUS=2 AUTOMODEL_MAX_LORAS=4 AUTOMODEL_MAX_LORA_RANK=64
#            AUTOMODEL_MAX_CPU_LORAS=8 AUTOMODEL_MICRO_BATCH_ROWS=4 AUTOMODEL_ACTIVATION_CHECKPOINTING=0.
#   verl     verl backend. Image: upstream verl's uv image (docker/Dockerfile.uv.cu130), the verl tree
#            at /workspace/verl and its wheels as a uv cache. Setup builds /workspace/verl/.venv, first
#            on the image's PATH, so the Ray head, its workers and the server run from it. Starts Ray
#            head + `python3 -m training` (TINKERCLOUD_BACKEND=verl), health-checks API_PORT. GPUS=4.
#   torchtitan  TorchTitan env. Image built from training/backends/torchtitan/docker: TorchTitan's CI image
#            with the torch build, the torchtitan wheel and the attention backend its release is validated
#            with, and the packages the server runs on. No registry holds it: build it on the node (that
#            directory's README). Starts Ray head + `python3 -m training` (TINKERCLOUD_BACKEND=torchtitan),
#            health-checks API_PORT. GPUS=2. The backend's required knobs default here and are overridable:
#            TORCHTITAN_TRAIN_GPUS=2 TORCHTITAN_PASS_TOKENS=4096. Targets k8s and docker.
#   mlx      MLX backend on an Apple Silicon Mac, target mac only. No image and no Ray: lib/setup_mac.sh
#            builds a uv venv from .github/server-requirements-macos.txt, the SDK and the cookbook. Starts
#            `python -m training` (TINKERCLOUD_BACKEND=mlx) bound to 127.0.0.1 (lib/mac.sh) and health-checks it.
#   Per-profile defaults (IMAGE, GPUS, NODE, BACKEND) are overridable by env vars;
#   The k8s target's KUBECONFIG, NS and default node come from the env or the site file (scripts/lib/cluster.sh).
#
# Sources
#   dev  (default when run inside the tinker-nemorl monorepo)
#        Bundle the LOCAL working trees — including uncommitted changes — of
#        tinker-cloud, RL, tinker_gmi, tinker-cookbook (monorepo siblings).
#   git  Self-contained: shallow-clone all four repos at pinned refs. Needs no
#        monorepo checkout; this is the user-facing path.
#        Override refs/URLs via env: TINKER_CLOUD_REPO/TINKER_CLOUD_REF,
#        RL_REPO/RL_REF, TINKER_GMI_REPO/TINKER_GMI_REF, COOKBOOK_REPO/COOKBOOK_REF.
#
# Targets (mirrored: same image, same in-container setup, only transport differs)
#   k8s     Pod on the kubecluster. Env: KUBECONFIG, NS, POD, NODE, GPUS.
#   docker  Local container on a GPU box. Env: CONTAINER, DATA_DIR, GPUS,
#           DOCKER (the docker command, which docker's arguments follow: "sudo docker"). In a shell without
#           the docker group run the whole deploy under sg: sg docker -c "<this script> --target docker".
#   slurm   One Slurm job on one node, the image run by pyxis + enroot (lib/slurm.sh). Env:
#           SLURM_CLUSTER (the cluster file, YAML: login, data_dir, squash_dir, time_limit, partition,
#           account, hf_cache_dir, registry_credentials; slurm_cluster_load says what each is), GPUS,
#           POD (the job name). A deployment whose job runs takes --code-only; a new one is refused
#           until its job is cancelled (`scancel`).
#   mac     An Apple Silicon Mac reached over ssh, profile mlx only. No container. Env: MAC_HOST (the ssh
#           host), MAC_DIR (the directory on the Mac that holds the code, the venv and the data; default
#           tinkercloud, under the ssh user's home). The Mac needs uv, python3 and valkey. Every deploy replaces the code,
#           brings the venv up to date and restarts the server, with or without --code-only. The server
#           listens on 127.0.0.1 only: nothing on a Mac stands between its port and the network. Only the
#           server MAC_DIR/server.pid names is stopped; a deploy is refused while another process answers
#           on the port (lib/mac.sh).
#
# --code-only  Skip pod/container creation; redeploy code + restart server. Refused while another server runs in the
#              target on a port of its own (somebody's run); STOP_OTHER_SERVERS=1 stops that one too.
#
# HF token: HF_TOKEN_FILE=<path>, written into the target as HF_TOKEN_POD_FILE, owner-only (lib/cluster.sh).
# Unset, it is huggingface_hub's own token file when one exists; otherwise the
# target's existing HF_TOKEN_POD_FILE is reused (--code-only only).
# API key: API_KEY_FILE=<path> makes that file's key the server's (lib/cluster.sh). Unset, the
# target keeps the key an earlier deploy or rotate gave it; a target that has none runs on the dev key.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Variables the caller set, before any profile default fills one in (--code-only, below).
CALLER_ENV=" $(compgen -e | tr '\n' ' ') "
PROFILE="${PROFILE:-nemo_rl}"
SOURCE=dev
TARGET=k8s
CODE_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --code-only) CODE_ONLY=1; shift ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

# --- profile: case by base image (the two images' stacks are incompatible) --
# Sets per-profile DEFAULTS; every one is overridable by the same-named env var.
# shellcheck source=scripts/lib/cluster.sh
# shellcheck disable=SC1091  # sourced by path at run time: KUBECONFIG, NS, DEFAULT_NODE
CLUSTER_SETTINGS_LATER=1 . "$SCRIPT_DIR/lib/cluster.sh"   # KUBECONFIG, NS, DEFAULT_NODE, require_cluster_settings, require_tunnel, kx, EX, EX_TIMEOUT, pod_cmd, ray_head, TRUST_DOMAIN_LABEL, SERVER_PATTERN, SERVER_STOP, API_PORT, HF_TOKEN_POD_FILE, HF_TOKEN_CHECK, secret_write, DEV_API_KEY, API_KEY_POD_FILE, api_key_file_check, api_key_ready, server_boot, SERVER_BOOT_TIMEOUT, SERVER_HEALTH, STATE_DIR, pod_memory_request, recreate_hint
[ "$TARGET" != k8s ] || require_cluster_settings   # the other targets use no cluster
BACKEND_ENV=()   # backend knobs as KEY=VAL, exported to the server process (step 6)
CONTAINER_USER=  # uid the container runs as; blank keeps the image's default user
case "$PROFILE" in
  nemo_rl)
    IMAGE="${IMAGE:-nvcr.io/nvidia/nemo-rl:v0.8.0}"
    BACKEND="${BACKEND:-nemo_rl}"
    GPUS="${GPUS:-4}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-tinkercloud-nemorl}"
    CONTAINER="${CONTAINER:-tinkercloud-nemorl}"
    RUN_SERVER=1 ;;   # Ray head + `python3 -m training` + health check
  megatron_bridge)
    # cu13 recipe env: builds bionemo-recipes evo2_megatron (megatron-bridge) so
    # the megatron_bridge backend can import megatron.bridge + the Evo2 classifier.
    IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.04-py3}"
    BACKEND="${BACKEND:-megatron_bridge}"
    GPUS="${GPUS:-2}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-evo2-recipe}"
    CONTAINER="${CONTAINER:-evo2-recipe}"
    RUN_SERVER=0 ;;   # env only until the megatron_bridge backend lands (stubs today)
  miles)
    # Miles/Slime backend. Miles + its Megatron/SGLang/TE stack are pre-installed
    # in the GMI base image (built from github.com/GavinZhu-GMI/miles); we overlay
    # only the tinker-cloud server code. The image is a PRIVATE GAR repo, so the
    # pod needs an imagePullSecret (IMAGE_PULL_SECRET, default gcp-secret).
    IMAGE="${IMAGE:-us-west1-docker.pkg.dev/devv-404803/gmi-test-repo/miles_tinker_seam:20260730a}"
    BACKEND="${BACKEND:-miles}"
    GPUS="${GPUS:-4}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-tinkercloud-miles}"
    CONTAINER="${CONTAINER:-tinkercloud-miles}"
    IMAGE_PULL_SECRET="${IMAGE_PULL_SECRET:-gcp-secret}"
    RUN_SERVER=1 ;;   # Ray head + `python3 -m training` (TINKERCLOUD_BACKEND=miles)
  automodel)
    # Built from training/backends/automodel/docker. Training runs from /opt/venv, vLLM from
    # /opt/vllm-env; the deploy installs pure-Python packages into the first
    # only (setup_container.sh) and never touches the second.
    IMAGE="${IMAGE:-us-west1-docker.pkg.dev/devv-404803/gmi-test-repo/tinkercloud-automodel:26.08.00-vllm26.09-plugin}"
    IMAGE_PULL_SECRET="${IMAGE_PULL_SECRET:-gar-secret}"
    BACKEND="${BACKEND:-automodel}"
    GPUS="${GPUS:-4}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-tinkercloud-automodel}"
    CONTAINER="${CONTAINER:-tinkercloud-automodel}"
    # AutomodelConfig has no defaults (a server without them fails at startup);
    # these are the deploy's. TRAIN_GPUS ranks per training group, the rest of
    # GPUS serve one vLLM per base model. MAX_LORAS: adapters resident on a
    # vLLM's GPU; a tenant holds two across an optimizer step (D20), so 4 is
    # two tenants. MAX_LORA_RANK: the largest LoRA rank create_model accepts.
    BACKEND_ENV=("AUTOMODEL_TRAIN_GPUS=${AUTOMODEL_TRAIN_GPUS:-2}" "AUTOMODEL_MAX_LORAS=${AUTOMODEL_MAX_LORAS:-4}"
      "AUTOMODEL_MAX_LORA_RANK=${AUTOMODEL_MAX_LORA_RANK:-64}" "AUTOMODEL_MAX_CPU_LORAS=${AUTOMODEL_MAX_CPU_LORAS:-8}"
      "AUTOMODEL_MICRO_BATCH_ROWS=${AUTOMODEL_MICRO_BATCH_ROWS:-4}"
      "AUTOMODEL_ACTIVATION_CHECKPOINTING=${AUTOMODEL_ACTIVATION_CHECKPOINTING:-0}")
    RUN_SERVER=1 ;;   # Ray head + `python3 -m training` (TINKERCLOUD_BACKEND=automodel)
  verl)
    IMAGE="${IMAGE:-verlai/verl:uv.cu130.dev5}"
    BACKEND="${BACKEND:-verl}"
    GPUS="${GPUS:-4}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-tinkercloud-verl}"
    CONTAINER="${CONTAINER:-tinkercloud-verl}"
    RUN_SERVER=1 ;;   # Ray head + `python3 -m training` (TINKERCLOUD_BACKEND=verl)
  torchtitan)
    IMAGE="${IMAGE:-torchtitan:v0.4.0}"
    BACKEND="${BACKEND:-torchtitan}"
    GPUS="${GPUS:-2}"
    NODE="${NODE:-$DEFAULT_NODE}"
    POD="${POD:-tinkercloud-torchtitan}"
    CONTAINER="${CONTAINER:-tinkercloud-torchtitan}"
    CONTAINER_USER=0   # the image's default user is not root and cannot create /app (setup_container.sh)
    # TorchtitanConfig has no defaults; these are the deploy's. TRAIN_GPUS: the ranks every model
    # holds, so GPUS / TRAIN_GPUS models train at once. PASS_TOKENS: the most tokens a rank takes in
    # one pass; a larger request is refused.
    BACKEND_ENV=("TORCHTITAN_TRAIN_GPUS=${TORCHTITAN_TRAIN_GPUS:-2}" "TORCHTITAN_PASS_TOKENS=${TORCHTITAN_PASS_TOKENS:-4096}")
    RUN_SERVER=1 ;;   # Ray head + `python3 -m training` (TINKERCLOUD_BACKEND=torchtitan)
  mlx)
    [ "$TARGET" = mac ] || { echo "ERROR: --profile mlx runs on a Mac: add --target mac"; exit 1; }
    IMAGE=   # no container
    BACKEND="${BACKEND:-mlx}"
    GPUS=0   # no Ray and no GPU count: MLX takes the Mac's one GPU
    [ -z "${API_KEY_FILE:-}" ] || { echo "ERROR: API_KEY_FILE is set, and the mac target's server takes the dev key only"; exit 1; }
    # 0 means "the container steps start no server" (the token and key files, the Ray head, server_boot).
    # This profile does run one: the mac target boots `python -m training` by lib/mac.sh's mac_server_boot
    RUN_SERVER=0 ;;
  *) echo "unknown --profile $PROFILE (the header of $0 lists the profiles)"; exit 1 ;;
esac
[ "$TARGET" != k8s ] || [ -n "$NODE" ] \
  || { echo "ERROR: no node: export NODE or DEFAULT_NODE, or set DEFAULT_NODE in $CLUSTER_SITE_FILE (scripts/lib/cluster.sh)"; exit 2; }

# --- shared config (IMAGE/GPUS/NODE/POD/CONTAINER/BACKEND set per-profile) --
IMAGE_PULL_SECRET="${IMAGE_PULL_SECRET:-}"   # non-empty only for private-registry profiles (miles)
SERVER_LOG="${SERVER_LOG:-/data/server1.log}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-}"
[ -z "$HF_TOKEN_FILE" ] && [ -s "$HOME/.cache/huggingface/token" ] && HF_TOKEN_FILE="$HOME/.cache/huggingface/token"
[ -z "$HF_TOKEN_FILE" ] || [ -s "$HF_TOKEN_FILE" ] || { echo "ERROR: HF_TOKEN_FILE '$HF_TOKEN_FILE' is missing or empty"; exit 1; }
API_KEY_FILE="${API_KEY_FILE:-}"
if [ -n "$API_KEY_FILE" ]; then
  [ "$RUN_SERVER" = 1 ] || { echo "ERROR: API_KEY_FILE is set, and profile $PROFILE runs no server"; exit 1; }
  api_key_file_check "$API_KEY_FILE"   # refused here, before anything is created; api_key_ready checks again at the write
fi
# k8s: a host directory in HF_HOME layout (hub/models--...) mounted at
# /data/.cache/huggingface, so weights outlive the pod and are shared by
# every pod on the node: HF_CACHE_HOSTPATH, from the env or the site file
# (lib/cluster.sh). Empty in the env, or in neither, keeps the cache in the pod's emptyDir.
# k8s: size of a PersistentVolumeClaim "<pod>-data" for /data (the cluster's
# default StorageClass), so checkpoints, metadata and logs outlive the pod.
# Blank keeps /data an emptyDir. The claim is left in place when the pod goes.
DATA_PVC_SIZE="${DATA_PVC_SIZE:-}"
POD_MEMORY_LIMIT="${POD_MEMORY_LIMIT:-256Gi}"   # host-RAM ceiling of the pod (k8s target), in Ki/Mi/Gi/Ti
POD_MEMORY_REQUEST=$(pod_memory_request "$POD_MEMORY_LIMIT") || exit 1
# k8s
# docker
DATA_DIR="${DATA_DIR:-/opt/dlami/nvme/$USER}"
DOCKER="${DOCKER:-docker}"

# git-mode repos/refs
TINKER_CLOUD_REPO="${TINKER_CLOUD_REPO:-https://github.com/GMISWE/tinker-cloud.git}"
TINKER_CLOUD_REF="${TINKER_CLOUD_REF:-main}"
RL_REPO="${RL_REPO:-https://github.com/GavinZhu-GMI/RL.git}"
RL_REF="${RL_REF:-001-dual-backend-support}"
TINKER_GMI_REPO="${TINKER_GMI_REPO:-https://github.com/GMISWE/tinker_gmi.git}"
TINKER_GMI_REF="${TINKER_GMI_REF:-main}"
COOKBOOK_REPO="${COOKBOOK_REPO:-https://github.com/GMISWE/tinker-cookbook.git}"
COOKBOOK_REF="${COOKBOOK_REF:-main}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# The environment of every target's container: the pod spec, `docker run` and the Slurm job take it from here.
TARGET_ENV=(PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false "TINKER_API_KEY=$DEV_API_KEY"
  "TINKERCLOUD_BACKEND=$BACKEND" ALLOW_PARTIAL_BATCHES=true HF_HOME=/data/.cache/huggingface
  CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_NVLS_ENABLE=0 NCCL_IGNORE_DISABLED_P2P=1)
# A k8s pod with nvidia.com/gpu 0 still listed every GPU of the host in nvidia-smi (observed 2026-12-07);
# "void" hides them. The docker target passes --gpus all whatever GPUS says.
[ "$TARGET" = k8s ] && [ "$GPUS" -eq 0 ] && TARGET_ENV+=(NVIDIA_VISIBLE_DEVICES=void)

# --- transport abstraction: CP <local> <remote-path>, EX "<script>" --------
if [ "$TARGET" = k8s ]; then
  require_tunnel
  CP() { kubectl -n "$NS" cp "$1" "$POD:$2"; }
  # EX, EX_TIMEOUT, EX_STDIN: lib/cluster.sh's
  # Capabilities the pod spec adds. Kubernetes fixes them at pod creation and
  # `kubectl apply` changes only the image, so an older pod keeps its old set.
  POD_CAPS="SYS_PTRACE"
  # the capabilities the pod spec adds that the live pod lacks, separated by spaces
  missing_pod_caps() {
    local live cap missing=""
    live=$(kx get pod "$POD" -o jsonpath='{.spec.containers[0].securityContext.capabilities.add}') \
      || { echo "ERROR: could not read pod $POD's capabilities" >&2; return 1; }
    for cap in $POD_CAPS; do
      case "$live" in *"\"$cap\""*) ;; *) missing+="${missing:+ }$cap" ;; esac
    done
    echo "$missing"
  }
  check_pod_caps() {
    local missing
    missing=$(missing_pod_caps) || exit 1
    [ -n "$missing" ] || return 0
    echo "ERROR: pod $POD lacks $missing, which the pod spec adds"
    recreate_hint "$0"
    exit 1
  }
elif [ "$TARGET" = docker ]; then
  # `sg docker -c` takes one command string and drops what follows it: `exec <container> ...` ran the shell's exec, and
  # --code-only took the exit 0 for a target without a server. docker prints this format also when no daemon answers.
  # shellcheck disable=SC2086  # DOCKER may carry words ("sudo docker")
  probe=$($DOCKER version --format arguments-arrive 2>&1) || true
  grep -qx arguments-arrive <<< "$probe" || {
    echo "ERROR: DOCKER='$DOCKER' does not hand its arguments to docker: 'version --format arguments-arrive' printed '$(head -1 <<< "$probe")'"
    echo "  In a shell without the docker group run the whole deploy under sg: sg docker -c \"$0 --target docker ...\""
    exit 1; }
  # shellcheck disable=SC2086
  CP() { $DOCKER cp "$1" "$CONTAINER:$2"; }
  # shellcheck disable=SC2086
  EX() { $DOCKER exec "$CONTAINER" bash -c "$(pod_cmd "$1")"; }
  # shellcheck disable=SC2086
  EX_TIMEOUT() { timeout "$1" $DOCKER exec "$CONTAINER" bash -c "$(pod_cmd "$2")" || true; }
  # shellcheck disable=SC2086
  EX_STDIN() { $DOCKER exec -i "$CONTAINER" bash -c "$(pod_cmd "$1")"; }
elif [ "$TARGET" = mac ]; then
  [ "$PROFILE" = mlx ] || { echo "ERROR: --target mac takes --profile mlx only: the other profiles are container images"; exit 1; }
  [ -n "${MAC_HOST:-}" ] || { echo "ERROR: --target mac needs MAC_HOST, the Mac's ssh host"; exit 1; }
  MAC_DIR="${MAC_DIR:-tinkercloud}"
  # the Mac's commands name the directory bare, and a `~` would be this machine's home or a directory named `~`
  [[ "$MAC_DIR" =~ ^[A-Za-z0-9_./-]+$ ]] || { echo "ERROR: MAC_DIR '$MAC_DIR' is not a plain [A-Za-z0-9_./-] path (relative to the Mac's home, or absolute)"; exit 1; }
  # shellcheck source=scripts/lib/mac.sh
  # shellcheck disable=SC1091
  . "$SCRIPT_DIR/lib/mac.sh"   # CP, EX, EX_TIMEOUT, mac_setup, mac_server_boot
elif [ "$TARGET" = slurm ]; then
  [ -n "${SLURM_CLUSTER:-}" ] || { echo "ERROR: --target slurm needs SLURM_CLUSTER, the cluster file (lib/slurm.sh)"; exit 1; }
  # shellcheck source=scripts/lib/slurm.sh
  # shellcheck disable=SC1091
  . "$SCRIPT_DIR/lib/slurm.sh"
  [ -z "$CONTAINER_USER" ] || { echo "ERROR: profile $PROFILE runs its container as uid $CONTAINER_USER, which --target slurm does not set"; exit 1; }
  slurm_cluster_load "$SLURM_CLUSTER"
  slurm_job_for "$CODE_ONLY"
else
  echo "unknown --target $TARGET"; exit 1
fi

# A new target has no token to reuse: refuse before anything is created.
if [ "$CODE_ONLY" = 0 ] && [ "$RUN_SERVER" = 1 ] && [ ! -s "$HF_TOKEN_FILE" ]; then
  echo "ERROR: a new $PROFILE target needs an HF token: HF_TOKEN_FILE='${HF_TOKEN_FILE}' is missing or empty"
  exit 1
fi

# --code-only keeps the running server's layout: NUM_GPUS and every BACKEND_ENV knob the
# caller did not set take the live server's value, not the profile default (a default
# AUTOMODEL_TRAIN_GPUS=2 on an 8-GPU server silently halves the training group).
if [ "$CODE_ONLY" = 1 ] && [ "$RUN_SERVER" = 1 ]; then
  live_env=$(EX "for p in \$(pgrep -f '$SERVER_PATTERN'); do tr '\0' '\n' < /proc/\$p/environ; done") \
    || { echo "ERROR: could not read the running server's environment on $TARGET"; exit 1; }
  if [ -z "$live_env" ]; then
    echo "==> --code-only: no server running; using the profile's layout"
  else
    live_of() { printf '%s\n' "$live_env" | sed -n "s/^$1=//p" | head -1; }
    keep() {  # $1 caller's variable name, $2 key in the server env, $3 value this deploy would use
      local live; live=$(live_of "$2")
      if [ -z "$live" ] || [ "$live" = "$3" ]; then printf '%s' "$3"
      elif [[ "$CALLER_ENV" == *" $1 "* ]]; then echo "==> --code-only: $2 $live -> $3 (set by the caller)" >&2; printf '%s' "$3"
      else echo "==> --code-only: keeping the running server's $2=$live (profile default $3)" >&2; printf '%s' "$live"
      fi
    }
    GPUS=$(keep GPUS NUM_GPUS "$GPUS")
    kept=()
    for kv in "${BACKEND_ENV[@]}"; do
      kept+=("${kv%%=*}=$(keep "${kv%%=*}" "${kv%%=*}" "${kv#*=}")")
    done
    BACKEND_ENV=("${kept[@]}")
  fi
fi
# refuse a bad knob before anything is created or stopped
if [ "$RUN_SERVER" = 1 ]; then BOOT_CMD=$(server_boot "$GPUS" "$BACKEND" "$SERVER_LOG" "${BACKEND_ENV[@]}"); fi

# --- 1. create the pod / container -----------------------------------------
if [ "$TARGET" = mac ]; then
  echo "==> [1/6] no container on a Mac: the environment is a uv venv under $MAC_DIR on $MAC_HOST"
elif [ "$CODE_ONLY" = 0 ]; then
  if [ "$TARGET" = slurm ]; then
    echo "==> [1/6] submitting Slurm job $POD ($GPUS GPUs, data: $SLURM_DATA_DIR)"
    slurm_submit
  elif [ "$TARGET" = k8s ]; then
    echo "==> [1/6] creating pod $POD on $NODE"
    # private-registry profiles (miles GAR image) need a pull secret; blank otherwise
    PULL_SECRET_YAML=""
    [ -n "$IMAGE_PULL_SECRET" ] && PULL_SECRET_YAML="imagePullSecrets: [{name: $IMAGE_PULL_SECRET}]"
    HF_MOUNT_YAML="" HF_VOLUME_YAML=""
    if [ -n "$HF_CACHE_HOSTPATH" ]; then
      HF_MOUNT_YAML="- {mountPath: /data/.cache/huggingface, name: hfcache}"
      HF_VOLUME_YAML="- {name: hfcache, hostPath: {path: $HF_CACHE_HOSTPATH, type: Directory}}"
    fi
    DATA_VOLUME_YAML="emptyDir: {}"
    if [ -n "$DATA_PVC_SIZE" ]; then
      DATA_VOLUME_YAML="persistentVolumeClaim: {claimName: $POD-data}"
    fi
    cat > "$TMP/pod.yaml" <<EOF
apiVersion: v1
kind: Pod
metadata:
  labels: {app: tinkercloud-nemorl}
  name: $POD
  namespace: $NS
spec:
  nodeName: $NODE          # bypasses scheduler; NoSchedule taints don't block
  restartPolicy: Never
  runtimeClassName: nvidia # MANDATORY: without it vLLM dies (no NVML)
  $PULL_SECRET_YAML
  tolerations:
  - {key: node.kubernetes.io/unschedulable, operator: Exists, effect: NoSchedule}
  containers:
  - name: tinkercloud
    image: $IMAGE
    # PID 1 adopts every process whose parent died (Ray workers, engine workers). bash reaps them;
    # sleep as PID 1 never does, and each one stays as a zombie for the pod's life.
    command: [bash, -c, "sleep infinity & wait"]
    # py-spy dump / ray stack attach to non-child processes (Ray workers);
    # the runtime's default capability set omits it and the host's Yama
    # ptrace_scope=1 then refuses the attach (observed: py-spy dump on a Ray
    # worker fails with EACCES)
    securityContext: {${CONTAINER_USER:+runAsUser: $CONTAINER_USER, }capabilities: {add: [${POD_CAPS// /, }]}}
    env:
$(for kv in "${TARGET_ENV[@]}"; do printf '    - {name: %s, value: "%s"}\n' "${kv%%=*}" "${kv#*=}"; done)
    resources:
      requests: {cpu: "16", memory: $POD_MEMORY_REQUEST, nvidia.com/gpu: $GPUS}
      limits: {cpu: "48", memory: $POD_MEMORY_LIMIT, nvidia.com/gpu: $GPUS}
    volumeMounts:
    - {mountPath: /dev/shm, name: shm}
    - {mountPath: /data, name: data}
    $HF_MOUNT_YAML
  volumes:
  - name: shm
    emptyDir: {medium: Memory, sizeLimit: 32Gi}
  - name: data
    $DATA_VOLUME_YAML
  $HF_VOLUME_YAML
EOF
    CREATED=$(kx get pod "$POD" --ignore-not-found -o jsonpath='{.metadata.creationTimestamp}')
    if [ -n "$CREATED" ]; then
      # the API server updates a pod's image in place and refuses a change to most other fields, a missing
      # capability included. Its words differ by field; each is a "Forbidden: " of an invalid pod (Kubernetes'
      # ValidatePodUpdate). A dry run asks first, so the deploy says what to do instead. Any other failure (RBAC,
      # a dropped tunnel, a spec that is wrong in itself) prints as it came.
      dry=$(kubectl apply --dry-run=server -f "$TMP/pod.yaml" 2>&1) || {
        # several causes print one a line, "* <field>: <kind>: ..."; one that is not Forbidden is the caller's to fix
        if grep '^\* ' <<< "$dry" | grep -qv 'Forbidden: '; then echo "$dry"; exit 1; fi
        case "$dry" in
          *"The Pod \"$POD\" is invalid: "*"Forbidden: "*)
            echo "ERROR: pod $POD exists (created $CREATED), and this deploy's spec differs from it in more than the image:" \
                 "redeploy its code with --code-only, or delete the pod and run this deploy again"
            # what this deploy's settings do under --code-only, which does not compare them with the pod's
            missing=$(missing_pod_caps) || exit 1
            [ -z "$missing" ] || echo "  it lacks $missing, which --code-only refuses too: only a new pod gets it"
            live_backend=$(kx get pod "$POD" -o jsonpath="$BACKEND_JSONPATH") || exit 1
            [ "$live_backend" = "$BACKEND" ] \
              || echo "  its backend differs: the pod has '$live_backend', this deploy '$BACKEND';" \
                      "--code-only with this profile replaces the pod's server with a $BACKEND one"
            live_gpus=$(kx get pod "$POD" -o jsonpath="$GPUS_JSONPATH") || exit 1
            [ "${live_gpus:-0}" = "$GPUS" ] \
              || echo "  its GPUs differ: the pod has ${live_gpus:-0}, this deploy $GPUS; run --code-only without GPUS="
            live_hf=$(kx get pod "$POD" -o jsonpath="$HF_CACHE_JSONPATH") || exit 1
            [ "$live_hf" = "$HF_CACHE_HOSTPATH" ] \
              || echo "  its HF cache differs: the pod has '$live_hf', this deploy '$HF_CACHE_HOSTPATH';" \
                      "HF_CACHE_HOSTPATH=$live_hf keeps the pod's"
            echo "  To recreate it as it runs now instead:"
            recreate_hint "$0" ;;
          *) echo "$dry" ;;
        esac
        exit 1
      }
      # the apply restarts the container of a running pod when the image differs, and its servers with it
      phase=$(kx get pod "$POD" -o jsonpath='{.status.phase}') || exit 1
      [ "$phase" != Running ] || refuse_other_servers
    fi
    # after the check above: a deploy that stops there leaves no claim behind
    if [ -n "$DATA_PVC_SIZE" ]; then
      # The pod sets nodeName, so the scheduler never picks a node for the
      # claim; a WaitForFirstConsumer class (local-path) then never provisions
      # it. The annotation is what the scheduler would have written.
      cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: $POD-data
  namespace: $NS
  annotations: {volume.kubernetes.io/selected-node: $NODE}
spec:
  accessModes: [ReadWriteOnce]
  resources: {requests: {storage: $DATA_PVC_SIZE}}
EOF
    fi
    kubectl apply -f "$TMP/pod.yaml"
    echo "==> waiting for Ready on $IMAGE (image pull can take ~5-10 min on a cold node)"
    # NB: GPUS must be <= the node's UNALLOCATED nvidia.com/gpu (idle pods still
    # hold their allocation); otherwise kubelet rejects with UnexpectedAdmissionError.
    # On an existing pod, apply changes only the image: kubelet restarts the
    # container in place (/data survives) while the old one still reports
    # Ready, so Ready counts only once the running container has the image.
    for _ in $(seq 1 240); do
      PHASE=$(kubectl -n "$NS" get pod "$POD" -o jsonpath='{.status.phase}')
      READY=$(kubectl -n "$NS" get pod "$POD" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}')
      RUNNING_IMAGE=$(kubectl -n "$NS" get pod "$POD" -o jsonpath='{.status.containerStatuses[0].image}')
      # the runtime may report a short name registry-qualified
      case "$RUNNING_IMAGE" in "$IMAGE"|*/"$IMAGE") ;; *) READY=False ;; esac
      [ "$READY" = True ] && break
      if [ "$PHASE" = Failed ]; then
        echo "ERROR: pod admission failed:"; kubectl -n "$NS" get pod "$POD" -o jsonpath='{.status.message}'; echo
        exit 1
      fi
      sleep 5
    done
    [ "$READY" = True ] || { echo "ERROR: pod not Ready on $IMAGE after 20 min (running: $RUNNING_IMAGE)"
      [ -z "$HF_CACHE_HOSTPATH" ] || echo "  it mounts the HF cache $HF_CACHE_HOSTPATH, which must exist on $NODE;" \
        "HF_CACHE_HOSTPATH= deploys without one"
      exit 1; }
  else
    echo "==> [1/6] starting container $CONTAINER (data: $DATA_DIR)"
    # only the API port leaves the container: Ray's ports and the vLLM servers stay inside it
    docker_env=(); for kv in "${TARGET_ENV[@]}"; do docker_env+=(-e "$kv"); done
    $DOCKER run -d --name "$CONTAINER" --init ${CONTAINER_USER:+--user $CONTAINER_USER} --gpus all -p "$API_PORT:$API_PORT" \
      --shm-size=32g -v "$DATA_DIR:/data" "${docker_env[@]}" \
      "$IMAGE" bash -c "sleep infinity & wait"   # bash as PID 1 reaps orphans; sleep does not
  fi
else
  echo "==> [1/6] --code-only: restarting server on existing $TARGET target"
  [ "$TARGET" = k8s ] && check_pod_caps
fi

# The policy admits, on every port, the pods of this pod's trust domain (Ray, NCCL bootstrap,
# vLLM), and anyone else on the API port only; egress stays open (model downloads). It takes
# effect only where the cluster's CNI enforces NetworkPolicy. Every deploy labels the pod and
# applies the policy, so a pod created before either existed gets both.
if [ "$TARGET" = k8s ]; then
  kx label pod "$POD" "$TRUST_DOMAIN_LABEL=$POD" --overwrite > /dev/null
  cat > "$TMP/netpol.yaml" <<EOF
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: $POD-trust-domain
  namespace: $NS
spec:
  podSelector: {matchLabels: {$TRUST_DOMAIN_LABEL: $POD}}
  policyTypes: [Ingress]
  ingress:
  - from: [{podSelector: {matchLabels: {$TRUST_DOMAIN_LABEL: $POD}}}]
  - ports: [{port: $API_PORT, protocol: TCP}]
EOF
  kx apply -f "$TMP/netpol.yaml" > /dev/null
  echo "    NetworkPolicy $POD-trust-domain: pods labelled $TRUST_DOMAIN_LABEL=$POD on every port, anyone on :$API_PORT (if the CNI enforces it)"
fi

# the megatron_bridge profile also bundles the bionemo-recipes evo2 recipe (built
# in-container). dev/monorepo only (submodule); git mode not supported for it.
EXTRA_TAR_PATHS=""
[ "$PROFILE" = megatron_bridge ] && EXTRA_TAR_PATHS="bionemo-recipes/recipes/evo2_megatron"
# nemo_rl dev deploys carry the megatron package of the RL checkout's Megatron-LM, with its uncommitted
# changes; setup_container overlays it on the commit's. A git deploy carries none.
[ "$PROFILE" = nemo_rl ] && [ "$SOURCE" = dev ] && \
  EXTRA_TAR_PATHS="RL/3rdparty/Megatron-LM/megatron"
# The Mac has no image to bring the server's packages: setup_mac.sh installs the Mac list, so the bundle carries it.
MAC_TAR_PATHS=""
[ "$TARGET" = mac ] && MAC_TAR_PATHS="tinker-cloud/.github/server-requirements-macos.txt"

# --- 2. gather code ---------------------------------------------------------
echo "==> [2/6] gathering code (source=$SOURCE)"
if [ "$SOURCE" = dev ]; then
  # monorepo layout: tinker-cloud/scripts/ -> monorepo root is two dirs up
  MONOREPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
  for d in tinker-cloud RL tinker_gmi tinker-cookbook; do
    [ -d "$MONOREPO/$d" ] || { echo "ERROR: $MONOREPO/$d missing (dev mode needs the monorepo)"; exit 1; }
  done
  if [ -n "$EXTRA_TAR_PATHS" ] && [ ! -d "$MONOREPO/$EXTRA_TAR_PATHS" ]; then
    echo "ERROR: $MONOREPO/$EXTRA_TAR_PATHS missing (a submodule not checked out: git submodule update --init --recursive; or a checkout from before it)"; exit 1
  fi
  SRC="$MONOREPO"
elif [ "$SOURCE" = git ]; then
  [ -n "$EXTRA_TAR_PATHS" ] && { echo "ERROR: --profile megatron_bridge needs --source dev (bionemo-recipes submodule)"; exit 1; }
  echo "    cloning: tinker-cloud@$TINKER_CLOUD_REF RL@$RL_REF tinker_gmi@$TINKER_GMI_REF tinker-cookbook@$COOKBOOK_REF"
  git clone -q --depth 1 --branch "$TINKER_CLOUD_REF" "$TINKER_CLOUD_REPO" "$TMP/src/tinker-cloud"
  [ -f "$TMP/src/tinker-cloud/scripts/lib/state_server.sh" ] || {
    echo "ERROR: tinker-cloud@$TINKER_CLOUD_REF is older than this deploy script's bundle layout; deploy it with its own scripts/deploy_tinkercloud.sh"; exit 1; }
  git clone -q --depth 1 --branch "$RL_REF"           "$RL_REPO"           "$TMP/src/RL"
  git clone -q --depth 1 --branch "$TINKER_GMI_REF"   "$TINKER_GMI_REPO"   "$TMP/src/tinker_gmi"
  git clone -q --depth 1 --branch "$COOKBOOK_REF"     "$COOKBOOK_REPO"     "$TMP/src/tinker-cookbook"
  SRC="$TMP/src"
else
  echo "unknown --source $SOURCE"; exit 1
fi
tar -C "$SRC" -czf "$TMP/code.tar.gz" \
  --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
  --exclude='.venv' --exclude='tinker-cookbook/attic' \
  tinker-cloud/training tinker-cloud/tests tinker-cloud/gates tinker-cloud/pyproject.toml \
  tinker-cloud/scripts/gates tinker-cloud/scripts/lib/pinned_checkout.sh tinker-cloud/scripts/lib/nemo_rl_env.sh \
  tinker-cloud/scripts/lib/state_server.sh \
  RL/nemo_rl \
  tinker_gmi/src tinker_gmi/pyproject.toml tinker_gmi/README.md \
  tinker-cookbook/tinker_cookbook tinker-cookbook/pyproject.toml tinker-cookbook/README.md \
  $EXTRA_TAR_PATHS $MAC_TAR_PATHS
echo "    bundle: $(du -h "$TMP/code.tar.gz" | cut -f1)"

# --- step 6 of every target, defined before the mac target's early exit --------
# start_server: runs BOOT_CMD in the target and judges the launch by the health probe; exits 1 when the
# server is not ready in time.
start_server() {
  echo "==> [6/6] starting API server (log: $SERVER_LOG)"
  # the exec's exit is no verdict (server_boot); the health probe below is
  EX_TIMEOUT "$SERVER_BOOT_TIMEOUT" "$BOOT_CMD"

  CODE=000
  for _ in $(seq 1 20); do
    CODE=$(EX "$SERVER_HEALTH") || true
    [ "$CODE" = 200 ] && break
    sleep 5
  done
  if [ "$CODE" = 200 ]; then
    echo "==> DONE: TinkerCloud healthy (target=$TARGET, source=$SOURCE, log=$SERVER_LOG)"
    [ "$TARGET" != slurm ] || echo "    job $JOB on node $(SL "squeue -h -j $JOB -o %N" < /dev/null), API port $API_PORT"
  else
    echo "==> FAILED health check; last server log lines:"
    EX "tail -20 $SERVER_LOG"
    exit 1
  fi
}

# --- 3. copy in --------------------------------------------------------------
[ "$RUN_SERVER" = 0 ] || refuse_other_servers   # step 4 stops every server; no file is written yet
if [ "$TARGET" = mac ]; then echo "==> [3/6] copying code into target"; else echo "==> [3/6] copying code + token into target"; fi
[ "$TARGET" != k8s ] || ex_long_idle "$SETUP_RUN"   # an earlier deploy's setup may still read the files below
CP "$TMP/code.tar.gz" /tmp/code.tar.gz
if [ "$TARGET" = mac ]; then
  # no token is copied: a Mac user's own Hugging Face login serves the downloads
  echo "==> [4/6] running the Mac setup"
  mac_setup "$SCRIPT_DIR/lib/setup_mac.sh"
  echo "==> [5/6] no Ray head: the $BACKEND backend runs in the server's process"
  SERVER_LOG=$MAC_DIR/server.log   # on the Mac, relative to the ssh user's home as MAC_DIR is
  BOOT_CMD=$(mac_server_boot "$BACKEND")
  start_server
  exit 0
fi
CP "$SCRIPT_DIR/lib/setup_container.sh" /tmp/setup_container.sh
if [ -n "$HF_TOKEN_FILE" ]; then
  secret_write "$HF_TOKEN_FILE" "$HF_TOKEN_POD_FILE"
fi
if [ "$RUN_SERVER" = 1 ]; then
  EX "$HF_TOKEN_CHECK" || {
    echo "ERROR: no HF token in target (or the exec failed); pass HF_TOKEN_FILE=<path>"; exit 1; }
else
  # a profile that runs no server: the token is optional
  EX "$HF_TOKEN_CHECK" > /dev/null || echo "    note: no HF token, or the exec failed (fine for public weights)"
fi

RL_COMMIT=$(git -C "$SRC/RL" rev-parse HEAD)
if [ "$PROFILE" = nemo_rl ]; then
  # the newest of the RL files the install reads (scripts/lib/nemo_rl_env.sh): a commit without it fails half way
  git -C "$SRC/RL" cat-file -e "$RL_COMMIT:docker/install_mooncake.sh" 2> /dev/null || {
    echo "ERROR: RL commit $RL_COMMIT has no docker/install_mooncake.sh, which the package install runs; deploy a later one"; exit 1; }
  # Before the submodule, NeMo RL took the bridge from Megatron-Bridge, and the setup had to delete Megatron-LM's copy.
  MLM_COMMIT=$(git -C "$SRC/RL" rev-parse -q --verify "$RL_COMMIT:3rdparty/Megatron-LM") || {
    echo "ERROR: RL commit $RL_COMMIT has no 3rdparty/Megatron-LM submodule, which the Megatron workers run on; deploy a later one"; exit 1; }
  # a dev deploy lays the local megatron package over the pinned one: uncommitted edits, not another version
  if [ "$SOURCE" = dev ] && [ "$(git -C "$SRC/RL/3rdparty/Megatron-LM" rev-parse HEAD)" != "$MLM_COMMIT" ]; then
    echo "ERROR: RL/3rdparty/Megatron-LM is not at $MLM_COMMIT, which RL commit $RL_COMMIT pins; run git submodule update there, or commit and push the new pin"; exit 1
  fi
  # the setup fetches this commit in the target: a commit that was never pushed must fail before the server stops
  EX "d=\$(mktemp -d) && git init -q --bare \$d && git -C \$d fetch -q --depth 1 --filter=tree:0 '$RL_REPO' $RL_COMMIT; rc=\$?; rm -rf \$d; exit \$rc" || {
    echo "ERROR: the target could not fetch RL commit $RL_COMMIT from $RL_REPO; push it, name its repository in RL_REPO, or leave the change uncommitted: a dev deploy carries it"; exit 1; }
fi

# --- 4. in-container setup ---------------------------------------------------
# A running server stops here, once: after every step that can fail without touching the target,
# before setup replaces its code and packages and step 5 its Ray head. A RUN_SERVER=0 profile runs
# no server.
if [ "$RUN_SERVER" = 1 ]; then
  # from the bundle: the setup has not put the script in place yet
  EX "set -o pipefail; tar xzOf /tmp/code.tar.gz tinker-cloud/scripts/lib/state_server.sh | bash -s start $STATE_DIR > /dev/null" || {
    echo "ERROR: the state server (Valkey) did not start in the target, or the exec failed; the API server was not stopped"; exit 1; }
  api_key_ready "$API_KEY_FILE"
  EX "$SERVER_STOP"
fi
echo "==> [4/6] running in-container setup (profile=$PROFILE)"
SETUP="PROFILE=$PROFILE RL_REPO='$RL_REPO' RL_COMMIT=$RL_COMMIT MILES_REPO='${MILES_REPO:-}' MILES_REF='${MILES_REF:-}' bash /tmp/setup_container.sh"
if [ "$TARGET" = k8s ]; then
  echo "    its output prints when it ends; until then: /tmp/$SETUP_RUN.log on the pod"
  EX_LONG "$SETUP_RUN" 21600 "$SETUP"
else
  EX "$SETUP"
fi

if [ "$RUN_SERVER" = 0 ]; then
  # env only: no Ray, no server
  case "$PROFILE" in
    megatron_bridge)   # no working evo2 server yet
      echo "==> DONE: Evo2 recipe env ready (profile=$PROFILE, target=$TARGET, image=$IMAGE)"
      echo "    code at /app/training; the recipe's venv at /workspace/evo2_megatron/.venv" ;;
    *) echo "ERROR: profile $PROFILE runs no server and names no closing message"; exit 1 ;;
  esac
  exit 0
fi

# --- 5. ray head -------------------------------------------------------------
echo "==> [5/6] ensuring Ray head is up"
EX "$(ray_head ensure "$GPUS")"
EX "ray status 2>/dev/null | grep GPU || true"

start_server

# The NetworkPolicy above holds only where the CNI enforces it, and the cluster's network is its operator's: a pod
# found open is a warning here, and the server stays up. Its verdict line says the rest.
if [ "$TARGET" = k8s ]; then
  "$SCRIPT_DIR/pod_ports_check.sh" "$POD" \
    || echo "WARNING: the deploy did not see $POD's ports closed to other pods (the line above); check again: $SCRIPT_DIR/pod_ports_check.sh $POD"
fi
