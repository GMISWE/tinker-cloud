#!/usr/bin/env bash
# Cases for pod_memory_request and recreate_hint of scripts/lib/cluster.sh, and for what the deploy script
# puts in the pod spec and the `docker run` line. kx and EX answer from a fake pod spec, so no cluster is needed.
# One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/pod_spec_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}

# the fake pod: GPU limit, memory limit, PVC and HF cache come from these variables; FAKE_MEM=FAIL fails that read
FAKE_GPUS="" FAKE_MEM=64Gi FAKE_PVC="" FAKE_HF=/mnt/hf
kx() {
  case "$*" in
    *nodeName*) echo node ;;
    *TINKERCLOUD_BACKEND*) echo automodel ;;
    *nvidia*) echo "$FAKE_GPUS" ;;
    *image*) echo img:1 ;;
    *limits.memory*) [ "$FAKE_MEM" != FAIL ] || return 1; echo "$FAKE_MEM" ;;
    *hfcache*) echo "$FAKE_HF" ;;
    *persistentVolumeClaim*) echo "$FAKE_PVC" ;;
    *"get pvc"*) echo 500Gi ;;
    *) echo "unexpected kx $*" >&2; return 1 ;;
  esac
}
EX() { echo none; }
export POD=p NS=ns   # read by cluster.sh's functions

case_is "a limit below 128Gi is the request" 64Gi "$(pod_memory_request 64Gi)"
case_is "a limit above 128Gi requests 128Gi" 128Gi "$(pod_memory_request 256Gi)"
case_is "a limit in Ti requests 128Gi" 128Gi "$(pod_memory_request 2Ti)"
pod_memory_request 64G > /dev/null 2>&1; case_is "a decimal unit is refused" 1 $?

# 2026-12-07: a pod with no GPU limit printed `GPUS=`, which the profile default turned into 4 GPUs
hint=$(recreate_hint deploy.sh)
case "$hint" in *" GPUS=0 "*) got=GPUS=0 ;; *) got=$(grep -o 'GPUS=[^ ]*' <<< "$hint") ;; esac
case_is "a pod without a GPU limit is recreated with GPUS=0" GPUS=0 "$got"
FAKE_GPUS=4
case_is "a pod with GPUs keeps its count" GPUS=4 "$(recreate_hint deploy.sh | grep -o 'GPUS=[^ ]*')"
# 2026-12-07: the hint copied a 64Gi limit under a fixed 128Gi request, and the recreate was refused
deploy=$here/../deploy_tinkercloud.sh
case_is "the deploy computes its request from the limit" 1 \
  "$(grep -c '^POD_MEMORY_REQUEST=$(pod_memory_request "$POD_MEMORY_LIMIT")' "$deploy")"
case_is "  and the pod spec requests it" 1 "$(grep -c 'requests: {cpu: "16", memory: $POD_MEMORY_REQUEST,' "$deploy")"
# The torchtitan image's default user is not root and cannot create /app: without the uid the deploy stops at
# setup_container.sh, on a cluster only.
case_is "the torchtitan profile's container runs as root" 1 \
  "$(sed -n '/^  torchtitan)/,/;;/p' "$deploy" | grep -c '^    CONTAINER_USER=0 ')"
case_is "  and the pod spec names that user" 1 \
  "$(grep -c 'securityContext: {${CONTAINER_USER:+runAsUser: $CONTAINER_USER, }capabilities' "$deploy")"
case_is "  and the docker container runs as that user" 1 \
  "$(grep -c 'DOCKER run .* ${CONTAINER_USER:+--user $CONTAINER_USER} ' "$deploy")"
case_is "an emptyDir pod is warned about" 1 "$(recreate_hint deploy.sh | grep -c 'emptyDir')"
FAKE_PVC=p-data
case_is "a PVC pod keeps its size" 1 "$(recreate_hint deploy.sh | grep -c 'DATA_PVC_SIZE=500Gi ')"
# a failed read must not print a command whose empty values the deploy's defaults fill in
FAKE_MEM=FAIL
case_is "a failed read prints no recreate command" 0 "$(recreate_hint deploy.sh | grep -c 'recreate it:')"

exit "$fails"
