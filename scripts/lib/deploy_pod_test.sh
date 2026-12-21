#!/usr/bin/env bash
# Cases for the k8s pod step of scripts/deploy_tinkercloud.sh: the HF cache a site file names, and a deploy onto a
# pod that exists. A stub kubectl on PATH answers from FAKE_* variables and keeps the pod spec the deploy applies;
# the deploy stops at that apply. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any is not ok.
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
  *capabilities.add*) printf '["SYS_PTRACE"]' ;;
  *nvidia*) printf 4 ;;
  *".image}"*) printf img:1 ;;
  *limits.memory*) printf 64Gi ;;
  *hfcache*|*persistentVolumeClaim*) ;;
  *" exec "*) echo none ;;
  *"apply --dry-run=server"*)
    case "${FAKE_FORBIDDEN:-}" in
      rbac) echo 'Error from server (Forbidden): pods "p" is forbidden: User "u" cannot patch resource "pods"' >&2; exit 1 ;;
      ?*) echo 'The Pod "p" is invalid: spec: Forbidden: pod updates may not change fields other than `spec.containers[*].image`' >&2; exit 1 ;;
    esac ;;
  *"apply -f "*) cp "${@: -1}" "$FAKE_DIR/pod.yaml"; exit 97 ;;
  *) echo "stub kubectl: unexpected $*" >&2; exit 1 ;;
esac
STUB
chmod +x "$T/bin/kubectl"
echo token > "$T/token"
deploy() {  # <site file> [VAR=value...]: run the deploy up to the stub's apply and print what it says
  printf '%s\n' "$1" > "$T/home/.config/tinkercloud/site.env"; shift
  rm -f "$T/pod.yaml"
  env -i USER=u PATH="$T/bin:$PATH" HOME="$T/home" FAKE_DIR="$T" HF_TOKEN_FILE="$T/token" POD=p "$@" \
    bash "$here/../deploy_tinkercloud.sh" --profile automodel 2>&1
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
deploy "$site" > /dev/null
case_is "  and with neither the pod has no HF cache" 0 "$(grep -c hfcache "$T/pod.yaml")"

# 2026-12-21: a deploy onto a pod another session had made printed Kubernetes' 60-line Forbidden diff
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=1)
case_is "a pod whose spec differs is not applied" "not applied" "$(applied)"
case_is "  the stop names the pod, its age and the two ways on" 1 \
  "$(grep -c '^ERROR: pod p exists (created 2026-12-20T01:02:03Z), .*--code-only, or delete the pod and run this deploy again$' <<< "$out")"
case_is "  and prints the recreate command" 1 "$(grep -c 'recreate it: kubectl -n ns delete pod p && POD=p GPUS=4 IMAGE=img:1 ' <<< "$out")"
case_is "  but not Kubernetes' refusal" 0 "$(grep -c 'may not change fields' <<< "$out")"
# a refusal that is not about the spec (RBAC, a dropped tunnel) is not reported as one
out=$(deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z FAKE_FORBIDDEN=rbac)
case_is "another refusal prints as it came" 1 "$(grep -c 'cannot patch resource' <<< "$out")"
case_is "  and is not called a spec that differs" 0 "$(grep -c 'differs from it' <<< "$out")"
deploy "$site" FAKE_CREATED=2026-12-20T01:02:03Z > /dev/null
case_is "an image change onto a pod that exists still applies" applied "$(applied)"
exit "$fails"
