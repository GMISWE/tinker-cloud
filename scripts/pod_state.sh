#!/usr/bin/env bash
# What the cluster holds right now, in two execs per pod: GPU-holding pods on
# the node, and for each tinkercloud pod its GPU memory, API server, Ray usage
# and live actors. Run it before any plan that assumes a pod or a free GPU;
# handoffs and memories record how to check, never the state (pod-ops).
#
# The last lines sum up each pod's training/ tree against this checkout:
# `STALE: <pod>...` for a tree that differs, `UNKNOWN: <pod>...` for a pod
# that printed no tree (a dropped exec, or no /app/training). A pod on
# neither line runs this checkout's tree.
#
#   scripts/pod_state.sh            # every pod in $NS whose name starts with tinkercloud-
#   scripts/pod_state.sh <pod>...   # these pods only
set -uo pipefail
# shellcheck source=scripts/lib/cluster.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/cluster.sh"   # KUBECONFIG, NS, kx, pod_cmd, ray_head, SERVER_PATTERN, API_PORT
require_tunnel
[ -n "$DEFAULT_NODE" ] || { echo "ERROR: DEFAULT_NODE is not set: export it, or set it in $CLUSTER_SITE_FILE" >&2; exit 2; }
export KX_TIMEOUT="${KX_TIMEOUT:-60}"

echo "== GPU-holding pods on $DEFAULT_NODE (allocatable: $(kx get node "$DEFAULT_NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}' 2>/dev/null || echo '?')) =="
kx get pods -A -o json 2>/dev/null | python3 -c '
import json, sys
for p in json.load(sys.stdin)["items"]:
    g = sum(int(c["resources"].get("limits", {}).get("nvidia.com/gpu", 0)) for c in p["spec"]["containers"])
    if g:
        print(f'"'"'  {p["metadata"]["namespace"]}/{p["metadata"]["name"]}  {p["status"]["phase"]}  gpus={g}  age={p["metadata"]["creationTimestamp"]}'"'"')
' || echo "  (pod list unavailable: control plane dropped)"

if [ $# -gt 0 ]; then PODS=("$@"); else
  mapfile -t PODS < <(kx get pods -o name 2>/dev/null | sed 's#^pod/##' | grep '^tinkercloud-' || true)
fi
[ ${#PODS[@]} -gt 0 ] || { echo "== no tinkercloud- pod in $NS =="; exit 0; }

# the deployed tree carries no git metadata: compare content hashes of training/*.py
LOCAL_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && find training -name '*.py' | LC_ALL=C sort | xargs sha256sum | cut -d' ' -f1 | sha256sum | cut -c1-12)
# the server packages CI pins to the pod image: the `==` lines of .github/server-requirements.txt
POD_PINS=$(grep -oE '^[A-Za-z0-9_.-]+==' "$(dirname "${BASH_SOURCE[0]}")/../.github/server-requirements.txt" | tr -d '=' | tr '\n' ' ')
[ -n "$POD_PINS" ] || { echo "pod_state: no pinned package in .github/server-requirements.txt" >&2; exit 1; }
stale=() unknown=()
state_file=$(mktemp); trap 'rm -f "$state_file"' EXIT
for pod in "${PODS[@]}"; do
  echo "== $pod =="
  # shellcheck disable=SC2016  # the string runs on the pod; its $ expand there
  kx exec "$pod" -- bash -c "$(pod_cmd '
    echo "  gpu MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr "\n" " ")"
    echo "  server:  $(curl -s -m 5 localhost:'"$API_PORT"'/health || echo DOWN)"
    ps -o pid=,etime=,args= -p "$(pgrep -d, -f "'"$SERVER_PATTERN"'")" 2>/dev/null | sed "s/^/  proc:    /"
    echo "  ray:     $(ray status 2>/dev/null | grep -Eo "[0-9.]+/[0-9.]+ GPU" | head -1 || echo "no head")"
    echo "  actors:  $(ray list actors --filter state=ALIVE 2>/dev/null | grep -c ALIVE) alive"
    echo "  pypi:    $(python3 -c "import importlib.metadata as m,sys
def v(p):
    try: return m.version(p)
    except m.PackageNotFoundError: return \"absent\"
print(*(p+\"=\"+v(p) for p in sys.argv[1:]))" '"$POD_PINS"')"
    files=$(cd /app 2>/dev/null && find training -name "*.py" 2>/dev/null | LC_ALL=C sort)
    if [ -n "$files" ]; then
      echo "  /app:    training/ tree $(cd /app && echo "$files" | xargs sha256sum 2>/dev/null | cut -d" " -f1 | sha256sum | cut -c1-12) (local: '"$LOCAL_TREE"')"
    else
      echo "  /app:    no training/*.py under /app"
    fi
  ')" 2>/dev/null | tee "$state_file"
  [ "${PIPESTATUS[0]}" -eq 0 ] || echo "  (exec dropped: state unknown past the last line)"
  case $(tree_verdict "$LOCAL_TREE" < "$state_file") in
    stale) stale+=("$pod") ;;
    unknown) unknown+=("$pod") ;;
  esac
  echo "  head:    $(kx exec "$pod" -- bash -c "$(pod_cmd "$(ray_head state)")" 2>/dev/null || echo "unknown (exec dropped)")"
done
[ ${#stale[@]} -eq 0 ] || echo "STALE: ${stale[*]} (training/ differs from this checkout; deploy_tinkercloud.sh --profile <backend> --code-only restages it and restarts the pod's server)"
[ ${#unknown[@]} -eq 0 ] || echo "UNKNOWN: ${unknown[*]} (no training/ tree read)"
