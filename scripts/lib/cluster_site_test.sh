#!/usr/bin/env bash
# Cases for the cluster settings of scripts/lib/cluster.sh: KUBECONFIG, NS, DEFAULT_NODE and TUNNEL_HINT from the
# environment or the site file. Each case sources cluster.sh in a clean shell, with HOME and the four settings
# its own. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/cluster_site_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want rc> <want output> <got rc> <got output>
  if [ "$2" = "$4" ] && [ "$3" = "$5" ]; then echo "ok $1"; else echo "not ok $1: want rc $2 '$3', got rc $4 '$5'"; fails=1; fi
}
# load <command after sourcing> [VAR=value ...]: cluster.sh sourced with only the given settings, HOME=$T
load() {
  local after=$1; shift
  env -i PATH="$PATH" HOME="$T" "$@" bash -c '. "$1/cluster.sh" && eval "$2"' _ "$here" "$after" 2>&1
}
show='printf "%s %s %s" "$KUBECONFIG" "$NS" "$DEFAULT_NODE"'
printf 'KUBECONFIG=/site/kube\nNS=site-ns\nDEFAULT_NODE=site-node\nTUNNEL_HINT="ssh site"\n' > "$T/site.env"

out=$(load "$show" TINKERCLOUD_SITE="$T/site.env"); rc=$?
case_is "the site file gives every setting the environment leaves unset" 0 "/site/kube site-ns site-node" "$rc" "$out"

out=$(load "$show" TINKERCLOUD_SITE="$T/site.env" NS=env-ns); rc=$?
case_is "a setting in the environment wins over the site file" 0 "/site/kube env-ns site-node" "$rc" "$out"

mkdir -p "$T/.config/tinkercloud" && cp "$T/site.env" "$T/.config/tinkercloud/site.env"
out=$(load "$show"); rc=$?
case_is "without TINKERCLOUD_SITE the file under HOME is read" 0 "/site/kube site-ns site-node" "$rc" "$out"
rm -r "$T/.config"

printf 'NS=x\nKUBECONFIG=$KUBE_DIR/kube\n' > "$T/broken.env"
out=$(load "$show" TINKERCLOUD_SITE="$T/broken.env"); rc=$?
case_is "a site file that fails stops the script, naming the file, not a setting" 2 \
  "ERROR: the site file $T/broken.env failed (its error is above)" "$rc" "$(tail -1 <<< "$out")"

printf 'false\nKUBECONFIG=/k\nNS=n\n' > "$T/false.env"
out=$(load "$show" TINKERCLOUD_SITE="$T/false.env"); rc=$?
case_is "a command that fails in the site file stops the script" 2 \
  "ERROR: the site file $T/false.env failed (its error is above)" "$rc" "$out"

printf 'echo loading site\nKUBECONFIG=/site/kube\nNS=site-ns\nDEFAULT_NODE=site-node\n' > "$T/talks.env"
out=$(load "$show" TINKERCLOUD_SITE="$T/talks.env" 2> /dev/null); rc=$?
case_is "what the site file prints shifts no setting" 0 "loading site
/site/kube site-ns site-node" "$rc" "$out"

printf 'KUBECONFIG=/k\nNS=n\nDEFAULT_NODE=d\nTUNNEL_HINT="ssh\nh1"\n' > "$T/lines.env"
out=$(load "$show" TINKERCLOUD_SITE="$T/lines.env"); rc=$?
case_is "a setting that spans lines stops the script" 2 \
  "ERROR: the site file $T/lines.env gives a setting that spans lines" "$rc" "$out"

out=$(load "$show" KUBECONFIG=/k NS=n); rc=$?
case_is "a script loads without a default node" 0 "/k n " "$rc" "$out"

out=$(load "$show" KUBECONFIG=/k DEFAULT_NODE=d); rc=$?
case_is "a setting in neither stops the script, naming it" 2 \
  "ERROR: NS is not set: export it, or set it in $T/.config/tinkercloud/site.env (scripts/lib/cluster.sh)" "$rc" "$out"

out=$(load "$show" TINKERCLOUD_SITE="$T/absent.env" KUBECONFIG=/k NS=n DEFAULT_NODE=d); rc=$?
case_is "a site file that was named and does not exist stops the script" 2 \
  "ERROR: TINKERCLOUD_SITE=$T/absent.env does not exist" "$rc" "$out"

refused='kubectl() { echo "dial tcp: connection refused"; return 1; }; require_tunnel'
out=$(load "$refused" TINKERCLOUD_SITE="$T/site.env"); rc=$?
case_is "a refused connection names the site's tunnel command" 2 \
  "kubectl: connection refused under /site/kube; restore the tunnel first: ssh site" "$rc" "$out"

out=$(load "$refused" KUBECONFIG=/k NS=n DEFAULT_NODE=d); rc=$?
case_is "without a tunnel command the message names none" 2 \
  "kubectl: connection refused under /k; restore the tunnel first" "$rc" "$out"

out=$(load 'echo loaded; require_cluster_settings' CLUSTER_SETTINGS_LATER=1); rc=$?
case_is "a script that defers the check loads without the settings and stops at its own check" 2 \
  "loaded
ERROR: KUBECONFIG is not set: export it, or set it in $T/.config/tinkercloud/site.env (scripts/lib/cluster.sh)" "$rc" "$out"

# deploy <target> [VAR=value ...]: the deploy script with only the given settings, on the default profile, which reads
# DEFAULT_NODE. The
# slurm target then stops on its missing cluster file, before it reaches a machine
deploy() { local target=$1; shift; env -i PATH="$PATH" HOME="$T" USER="$USER" "$@" bash "$here/../deploy_tinkercloud.sh" --target "$target" 2>&1; }
out=$(deploy slurm); rc=$?
case_is "a deploy to a target without a cluster reads its profile without a setting" 1 \
  "ERROR: --target slurm needs SLURM_CLUSTER, the cluster file (lib/slurm.sh)" "$rc" "$(tail -1 <<< "$out")"
out=$(deploy k8s KUBECONFIG=/k NS=n); rc=$?
case_is "a deploy to the k8s target without a node stops on it" 2 \
  "ERROR: no node: export NODE or DEFAULT_NODE, or set DEFAULT_NODE in $T/.config/tinkercloud/site.env (scripts/lib/cluster.sh)" "$rc" "$out"
out=$(deploy k8s); rc=$?
case_is "a deploy to the k8s target stops on the first missing setting" 2 \
  "ERROR: KUBECONFIG is not set: export it, or set it in $T/.config/tinkercloud/site.env (scripts/lib/cluster.sh)" "$rc" "$out"

exit "$fails"
