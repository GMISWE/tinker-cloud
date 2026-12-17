#!/usr/bin/env bash
# Cases for tree_verdict of scripts/lib/cluster.sh, on the lines scripts/pod_state.sh prints for one pod. No
# cluster is needed. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/pod_tree_test.sh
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
pod_lines() {  # <tree line>: a pod's state as pod_state.sh prints it
  printf '  gpu MiB: 0 0 \n  server:  DOWN\n%s\n' "$1"
}
local_tree=40493f078ba7

# catches: a pod on this checkout's tree named STALE, so every run asks for a restage
case_is "the checkout's tree is the same" same \
  "$(pod_lines "  /app:    training/ tree 40493f078ba7 (local: $local_tree)" | tree_verdict "$local_tree")"
# catches: a pod left on an older tree passing unnamed (2026-12-08: one served a tree older than the pin)
case_is "another tree is stale" stale \
  "$(pod_lines "  /app:    training/ tree a2a431884075 (local: $local_tree)" | tree_verdict "$local_tree")"
# catches: a dropped exec read as a matching tree, or as a stale one with advice to restart a pod nobody saw
case_is "a dropped exec is unknown" unknown "$(printf '  gpu MiB: 0 0 \n' | tree_verdict "$local_tree")"
case_is "no output is unknown" unknown "$(tree_verdict "$local_tree" < /dev/null)"
# catches: a pod without the code hashed as empty input and named STALE
case_is "a pod without the tree is unknown" unknown \
  "$(pod_lines "  /app:    no training/*.py under /app" | tree_verdict "$local_tree")"
# catches: pod_state.sh's tree line reworded away from what tree_verdict reads, so every pod turns unknown
case_is "pod_state.sh prints the line tree_verdict reads" 1 \
  "$(grep -c 'echo "  /app:    training/ tree \$(.*) (local: ' "$here/../pod_state.sh")"
exit $fails
