#!/usr/bin/env bash
# Cases for EX_LONG and ex_long_idle of scripts/lib/cluster.sh, and for pod_rotate_server.sh beside a live setup. EX
# runs its command in a local shell, so no pod is needed. One line per case, `ok <case>` or `not ok <case>`; exit 1 if
# any is not ok.
#
#   scripts/lib/cluster_long_exec_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
export WAIT_RC_POLL=1
name=ex_long_case_$$   # EX_LONG keeps its files in /tmp/<name>.*
T=$(mktemp -d); trap 'rm -rf "$T" /tmp/$name.*' EXIT
fails=0
case_is() {  # <name> <want rc> <want stdout> <got rc> <got stdout>
  if [ "$2" = "$4" ] && [ "$3" = "$5" ]; then echo "ok $1"; else echo "not ok $1: want rc $2 '$3', got rc $4 '$5'"; fails=1; fi
}
EX() { bash -c "$1"; }
EX_STDIN() { bash -c "$1"; }

out=$(EX_LONG $name 20 "echo one; X='a b' bash -c 'echo \$X'; exit 3" 2>/dev/null)
case_is "a long run's output and status" 3 $'one\na b' $? "$out"

# the launch's exec and the first poll drop: the run goes on and its status is still the answer
EX() {
  bash -c "$1" > "$T/ex.out"; local rc=$?
  case "$1" in *setsid*|*"echo gone"*) [ -e "$T/dropped.${1:0:3}" ] || { touch "$T/dropped.${1:0:3}"; return 1; } ;; esac
  cat "$T/ex.out"; return $rc
}
out=$(EX_LONG $name 20 "sleep 2; echo survived" 2>/dev/null)
case_is "a long run whose execs dropped" 0 survived $? "$out"
case_is "  and both drops happened" 0 2 0 "$(find "$T" -name 'dropped.*' | wc -l)"

# a second run of the name while one is alive would replace the files the first one reads
EX() { bash -c "$1"; }
echo 'sleep 20' > /tmp/$name.run; bash /tmp/$name.run & first=$!
out=$(EX_LONG $name 5 "echo second" 2>/dev/null); case_is "a second long run beside a live one is refused" 1 "" $? "$out"
case_is "  and leaves the first one's file" 0 "sleep 20" 0 "$(cat /tmp/$name.run)"
pkill -P $first; kill $first 2>/dev/null; wait $first 2>/dev/null

# a server booted on a half-installed environment: the setup outlives the deploy that started it
mkdir "$T/bin"; echo tml-0123456789abcdef0123456789abcdef > "$T/key"; chmod 600 "$T/key"
cat > "$T/bin/kubectl" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$CALLS"
case "$*" in
  *"/tmp/tinkercloud_setup[.]run"*) echo "$SETUP_ALIVE" ;;
  *"/tmp/tinkercloud_setup.rc"*) cmd=${*: -1}; bash -c "${cmd//\/tmp\//$POD_TMP/}" ;;
esac
STUB
printf '#!/bin/sh\n' > "$T/bin/sleep"; chmod +x "$T/bin/"*
export POD_TMP=$T/pod_tmp; mkdir "$POD_TMP"   # what the last setup left in the pod's /tmp
rotate() {  # <yes|no>: whether the pod's setup is alive; prints whether the rotate went on to stop the server
  : > "$T/calls"
  CALLS=$T/calls SETUP_ALIVE=$1 API_KEY_FILE=$T/key POD=p BACKEND=nemo_rl PATH=$T/bin:$PATH "$here/../pod_rotate_server.sh" log > "$T/out" 2>&1
  grep -qF -- "$SERVER_STOP" "$T/calls" && echo stopped || echo kept
}
case_is "a rotate beside a live setup leaves the server" 0 "kept 1" 0 "$(rotate yes) $(grep -c 'run is still alive on p' "$T/out")"
# the deploy whose setup it is would boot its server on the new key
case_is "  and the API key" 0 0 0 "$(grep -cF -- "$API_KEY_POD_FILE.new" "$T/calls")"
case_is "  and replaces both when no setup runs" 0 "stopped yes" 0 \
  "$(rotate no) $(grep -qF -- "$API_KEY_POD_FILE.new" "$T/calls" && echo yes || echo no)"
# NeMo RL runs on a half-installed environment without a word
refused() { grep -c 'the last setup on p did not end well' "$T/out"; }
touch "$POD_TMP/tinkercloud_setup.run"; echo 1 > "$POD_TMP/tinkercloud_setup.rc"
case_is "a rotate after a setup that failed leaves the server" 0 "kept 1" 0 "$(rotate no) $(refused)"
rm "$POD_TMP/tinkercloud_setup.rc"   # a killed setup writes no status
case_is "  and after one that was killed" 0 "kept 1" 0 "$(rotate no) $(refused)"
echo 0 > "$POD_TMP/tinkercloud_setup.rc"
case_is "  and after one that ended well replaces it" 0 "stopped 0" 0 "$(rotate no) $(refused)"
exit $fails
