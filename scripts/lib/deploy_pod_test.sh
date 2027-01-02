#!/usr/bin/env bash
# Cases for the k8s pod step of scripts/deploy_tinkercloud.sh: the HF cache a site file names, and a deploy onto a
# pod that exists. A stub kubectl on PATH answers from FAKE_* variables and keeps the pod spec the deploy applies;
# the deploy stops at that apply. Also the DOCKER values its docker target takes, with a stub docker that stops the
# deploy at `docker run`. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any is not ok.
#
#   scripts/lib/deploy_pod_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
mkdir -p "$T/bin" "$T/home/.config/tinkercloud"
cat > "$T/bin/kubectl" <<'STUB'
#!/usr/bin/env bash
case "$*" in
  *" version "*) ;;
  *creationTimestamp*) printf '%s' "${FAKE_CREATED:-}" ;;
  *capabilities.add*) printf '%s' "${FAKE_CAPS-[\"SYS_PTRACE\"]}" ;;
  *nodeName*) printf node-b ;;
  *TINKERCLOUD_BACKEND*) printf '%s' "${FAKE_BACKEND-nemo_rl}" ;;
  *nvidia*) printf 4 ;;
  *".image}"*) printf img:1 ;;
  *limits.memory*) printf 64Gi ;;
  *hfcache*|*persistentVolumeClaim*) ;;
  *" exec "*"another server runs here"*) [ -z "${FAKE_OTHER_SERVER:-}" ] || { echo "ERROR: another server runs here"; exit 1; } ;;
  *" exec "*) echo none ;;
  *"apply --dry-run=server"*)
    case "${FAKE_FORBIDDEN:-}" in
      rbac) echo 'Error from server (Forbidden): pods "p" is forbidden: User "u" cannot patch resource "pods"' >&2; exit 1 ;;
      container) echo 'The Pod "p" is invalid: spec.containers: Forbidden: pod updates may not add or remove containers' >&2; exit 1 ;;
      toleration) printf 'The Pod "p" is invalid: \n* spec.tolerations: Forbidden: existing toleration can not be modified except its tolerationSeconds\n' >&2; exit 1 ;;
      mixed) printf 'The Pod "p" is invalid: \n* spec.volumes[2].hostPath.path: Invalid value: "/a/../b": must not contain dots\n* spec: Forbidden: pod updates may not change fields other than image\n' >&2; exit 1 ;;
      invalid) echo 'The Pod "p" is invalid: spec.containers[0].image: Required value' >&2; exit 1 ;;
      ?*) echo 'The Pod "p" is invalid: spec: Forbidden: pod updates may not change fields other than `spec.containers[*].image`' >&2; exit 1 ;;
    esac ;;
  *"apply -f -"*) cat > "$FAKE_DIR/claim.yaml" ;;
  *status.phase*) printf '%s' "${FAKE_PHASE:-Pending}" ;;
  *status.conditions*) printf False ;;
  *status.containerStatuses*) ;;
  *"apply -f "*) [ -z "${FAKE_NOT_READY:-}" ] || exit 0; cp "${@: -1}" "$FAKE_DIR/pod.yaml"; exit 97 ;;
  *) echo "stub kubectl: unexpected $*" >&2; exit 1 ;;
esac
STUB
cat > "$T/bin/docker" <<'STUB'
#!/usr/bin/env bash
[ "${1:-}" != -c ] || shift 2   # docker's own -c, which names a context
case "$*" in
  "") echo "Usage:  docker [OPTIONS] COMMAND" ;;
  "version --format "*) echo "$3"; [ -z "${FAKE_NO_DAEMON:-}" ] || { echo "no daemon" >&2; exit 1; } ;;
  "run "*) [ -z "${FAKE_NO_DAEMON:-}" ] || { echo "no daemon" >&2; exit 1; }; echo "stub docker: run"; exit 97 ;;
  *) echo "stub docker: unexpected $*" >&2; exit 1 ;;
esac
STUB
printf '#!/bin/sh\nexec sh -c "$3"\n' > "$T/bin/sg"   # sg <group> -c <command>, without the group
printf '#!/bin/sh\n' > "$T/bin/sleep"   # the wait for Ready polls without its pauses
chmod +x "$T/bin/"*
echo token > "$T/token"
deploy() {  # <site file> [VAR=value...]: run the deploy up to the stub's apply and print what it says
  printf '%s\n' "$1" > "$T/home/.config/tinkercloud/site.env"; shift
  rm -f "$T/pod.yaml" "$T/claim.yaml"
  env -i USER=u PATH="$T/bin:$PATH" HOME="$T/home" FAKE_DIR="$T" HF_TOKEN_FILE="$T/token" POD=p "$@" \
    bash -c 'exec bash "$0" --profile automodel ${TARGET_ARG:+--target "$TARGET_ARG"} ${CODE_ONLY_ARG:+--code-only} 2>&1' "$here/../deploy_tinkercloud.sh"
}
applied() { [ -f "$T/pod.yaml" ] && echo applied || echo "not applied"; }
site='KUBECONFIG=/k
NS=ns
DEFAULT_NODE=node'

# 2026-12-21: an automodel deploy without HF_CACHE_HOSTPATH made a pod without the shared HF cache
deploy "$site
HF_CACHE_HOSTPATH=/site/hf" > /dev/null
case_is "a site file's HF cache is mounted" 1 "$(grep -c 'hostPath: {path: /site/hf, type: Directory}' "$T/pod.yaml")"
deploy "$site
HF_CACHE_HOSTPATH=/site/hf" HF_CACHE_HOSTPATH=/env/hf > /dev/null
case_is "  the caller's own wins over it" 1 "$(grep -c 'hostPath: {path: /env/hf, type: Directory}' "$T/pod.yaml")"
deploy "$site
HF_CACHE_HOSTPATH=/site/hf" HF_CACHE_HOSTPATH= > /dev/null
case_is "  an empty one of the caller's means no HF cache" 0 "$(grep -c hfcache "$T/pod.yaml")"
deploy "$site" > /dev/null
case_is "  and with neither the pod has no HF cache" 0 "$(grep -c hfcache "$T/pod.yaml")"

# 2026-12-21: a deploy onto a pod another session had made printed Kubernetes' 60-line Forbidden diff
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1)
case_is "a pod whose spec differs is not applied" "not applied" "$(applied)"
case_is "  the stop names the pod, its age and the two ways on" 1 \
  "$(grep -c '^ERROR: pod p exists (created 2026-12-20T01:02:03Z), .*--code-only, or delete the pod and run this deploy again$' <<< "$out")"
case_is "  and prints the recreate command" 1 "$(grep -c 'recreate it: kubectl -n ns delete pod p && POD=p NODE=node-b GPUS=4 IMAGE=img:1 ' <<< "$out")"
# the deploy's own node and profile (node, automodel) are what the pod may differ in
case_is "  with the pod's profile, not the deploy's" 1 "$(grep -c 'deploy_tinkercloud.sh --profile nemo_rl$' <<< "$out")"
case_is "  and says before it that the profile is read from the backend" 1 \
  "$(grep -B1 'recreate it:' <<< "$out" | grep -c 'deployed with BACKEND=nemo_rl, name its own profile')"
# the stub's pod has no HF cache: without the empty value the site file's would give the new pod one
case_is "  which keeps a pod without an HF cache without one" 1 "$(grep -c ' HF_CACHE_HOSTPATH= [^ ]*deploy_tinkercloud.sh ' <<< "$out")"
case_is "  but not Kubernetes' refusal" 0 "$(grep -c 'may not change fields' <<< "$out")"
out=$(deploy "$site
HF_CACHE_HOSTPATH=/site/hf" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 DATA_PVC_SIZE=5Gi)
case_is "  a cache only the site file names is said, with the setting that keeps the pod's" 1 \
  "$(grep -c "the pod has '', this deploy '/site/hf'; HF_CACHE_HOSTPATH= keeps the pod's" <<< "$out")"
case_is "  and no volume claim is left behind" "no claim" "$([ -e "$T/claim.yaml" ] && echo claim || echo "no claim")"
# a pod from before the spec added a capability: a check of its own once stopped the deploy first, without these lines
out=$(deploy "$site
HF_CACHE_HOSTPATH=/site/hf" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 FAKE_CAPS=)
case_is "a pod that lacks a capability gets the same stop" 2 \
  "$(grep -c -e '^ERROR: pod p exists (created 2026-12-20T01:02:03Z)' -e 'its HF cache differs' <<< "$out")"
case_is "  and is told --code-only is no way on for it" 1 "$(grep -c 'lacks SYS_PTRACE, which --code-only refuses too' <<< "$out")"
case_is "a pod of another backend is told what --code-only would do to its server" 1 \
  "$(grep -c "the pod has 'nemo_rl', this deploy 'automodel'; --code-only .* replaces the pod's server" <<< "$out")"
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 FAKE_BACKEND=automodel)
case_is "  and one that has both gets neither line" 0 "$(grep -c -e 'its backend differs' -e 'it lacks' <<< "$out")"
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 FAKE_BACKEND=)
line=$(sed -n 's/^  recreate it: //p' <<< "$out")
case_is "a pod that names no backend gets the command with its profile left open" 1 "$(grep -c -- '--profile <its profile>$' <<< "$line")"
bash -n <<< "$line" 2> /dev/null
case_is "  which no shell runs as it stands" 2 $?
# Kubernetes words the refusal by the field; a match on one wording printed the others raw
for field in container toleration; do
  out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=$field)
  case_is "a refused $field change gets the same stop and recreate command" 2 \
    "$(grep -c -e '^ERROR: pod p exists (created 2026-12-20T01:02:03Z)' -e 'recreate it:' <<< "$out")"
  case_is "  without Kubernetes' text" 0 "$(grep -c 'is invalid' <<< "$out")"
done
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=invalid)
case_is "a spec that is wrong in itself prints as it came" 1 "$(grep -c 'Required value' <<< "$out")"
# the caller deleted the pod as told, and the new one was refused for the same wrong value
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=mixed)
case_is "  also beside a refused change, with no word of deleting the pod" "1 0" \
  "$(grep -c 'Invalid value' <<< "$out") $(grep -c 'delete' <<< "$out")"
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 GPUS=8)
case_is "a pod with another GPU count is told how --code-only keeps it" 1 \
  "$(grep -c 'the pod has 4, this deploy 8; run --code-only without GPUS=$' <<< "$out")"
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1 FAKE_BACKEND=fake)
case_is "a backend that is no profile leaves the command's profile open" 1 "$(grep -c -- '--profile <its profile>$' <<< "$out")"
# a refusal that is not about the spec (RBAC, a dropped tunnel) is not reported as one
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=rbac)
case_is "another refusal prints as it came" 1 "$(grep -c 'cannot patch resource' <<< "$out")"
case_is "  and is not called a spec that differs" 0 "$(grep -c 'differs from it' <<< "$out")"
deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z > /dev/null
case_is "an image change onto a pod that exists still applies" applied "$(applied)"
# the apply restarts the container, so a check after it finds no server left to spare
deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_PHASE=Running FAKE_OTHER_SERVER=1 > /dev/null
case_is "  but not while somebody's server runs there" "not applied" "$(applied)"
deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_PHASE=Running FAKE_OTHER_SERVER=1 STOP_OTHER_SERVERS=1 > /dev/null
case_is "  unless STOP_OTHER_SERVERS=1" applied "$(applied)"
deploy "$site" DATA_PVC_SIZE=5Gi > /dev/null
case_is "a new pod with a volume claim gets the claim" 1 "$(grep -c 'storage: 5Gi' "$T/claim.yaml")"
# the site's cache directory may be missing on another node; the mount then holds the pod in ContainerCreating
out=$(deploy "$site
HF_CACHE_HOSTPATH=/site/hf" NODE=other FAKE_NOT_READY=1)
case_is "a pod that never gets Ready names the cache directory its node needs" 1 \
  "$(grep -c 'HF cache /site/hf, which must exist on other; HF_CACHE_HOSTPATH= deploys without one' <<< "$out")"
out=$(deploy "$site" CODE_ONLY_ARG=1 FAKE_CAPS=)
case_is "--code-only refuses a pod that lacks a capability" 1 "$(grep -c '^ERROR: pod p lacks SYS_PTRACE' <<< "$out")"

# 2027-01-02: under the documented DOCKER="sg docker -c" no docker command ran, and --code-only said "no server running"
refused="^ERROR: DOCKER='sg docker -c.*' does not hand its arguments to docker"
out=$(deploy "$site" TARGET_ARG=docker DOCKER="sg docker -c")
case_is "a DOCKER that drops its arguments is refused before step 1" "1 0" \
  "$(grep -c "$refused" <<< "$out") $(grep -c '1/6' <<< "$out")"
out=$(deploy "$site" TARGET_ARG=docker DOCKER="sg docker -c" CODE_ONLY_ARG=1)
case_is "  by --code-only too, which reads no server from it" "1 0" \
  "$(grep -c "$refused" <<< "$out") $(grep -c 'no server running' <<< "$out")"
# this one does run docker, bare: it prints its usage and exits 0
out=$(deploy "$site" TARGET_ARG=docker DOCKER="sg docker -c docker")
case_is "  and so is one that runs docker without them" 1 "$(grep -c "$refused" <<< "$out")"
for value in "env docker" "docker -c box"; do
  out=$(deploy "$site" TARGET_ARG=docker DOCKER="$value")
  case_is "DOCKER='$value' reaches docker run" 1 "$(grep -c '^stub docker: run$' <<< "$out")"
done
out=$(deploy "$site" TARGET_ARG=docker FAKE_NO_DAEMON=1)
case_is "a docker without its daemon is not called a wrong DOCKER" "1 0" \
  "$(grep -c '^no daemon$' <<< "$out") $(grep -c 'DOCKER=' <<< "$out")"
exit "$fails"
