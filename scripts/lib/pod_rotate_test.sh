#!/usr/bin/env bash
# Cases for what scripts/pod_rotate_server.sh refuses while the running server still serves. A stub kubectl records
# each command and fails the one FAKE_FAIL names. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any
# is not ok.
#
#   scripts/lib/pod_rotate_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
cat > "$T/kubectl" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$FAKE_CALLS"
case "$*" in
  *"$FAKE_FAIL"*) exit 1 ;;
  *"echo yes || echo no"*) echo no ;;   # no setup runs on the pod
esac
STUB
chmod +x "$T/kubectl"
# catches: a state server that cannot start (no script on an older pod, a full disk), found only after the API server
# was stopped
out=$(PATH=$T:$PATH KUBECONFIG=/k NS=ns DEFAULT_NODE=node POD=p BACKEND=fake FAKE_CALLS=$T/calls \
  FAKE_FAIL='state_server.sh start' "$here/../pod_rotate_server.sh" log 2>&1); rc=$?
case_is "a pod whose state server does not start is refused, and says how to go on" "1 1" "$rc $(grep -c 'redeploy it: POD=p .*--code-only' <<< "$out")"
case_is "  before its server is stopped" 0 "$(grep -c pkill "$T/calls")"
# catches: a state URL, which may hold a password, on a command line that every process list shows
out=$(PATH=$T:$PATH KUBECONFIG=/k NS=ns DEFAULT_NODE=node POD=p BACKEND=fake FAKE_CALLS=$T/url_calls \
  FAKE_FAIL=nothing "$here/../pod_rotate_server.sh" log TINKERCLOUD_STATE_URL=redis://:pw@h 2>&1); rc=$?
case_is "a state URL as KEY=VAL is refused before the server is stopped" "1 1 0" \
  "$rc $(grep -c 'TINKERCLOUD_STATE_URL as KEY=VAL' <<< "$out") $(cat "$T/url_calls" 2> /dev/null | grep -c pkill)"
exit $fails
