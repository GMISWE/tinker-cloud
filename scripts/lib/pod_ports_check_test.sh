#!/usr/bin/env bash
# Cases for scripts/pod_ports_check.sh. A stub kubectl on PATH runs the script's pod program here, at 127.0.0.2:
# the pod's own ports are this machine's, and the other pod reaches the ports of FAKE_REACHED. One line per case,
# `ok <case>` or `not ok <case>`; exit 1 if any is not ok.
#
#   scripts/lib/pod_ports_check_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'kill "${listener:-}" "${stalled:-}" 2> /dev/null; rm -rf "$T"' EXIT
fails=0
mkdir "$T/bin" "$T/lib"
cat > "$T/bin/kubectl" <<'STUB'
#!/usr/bin/env bash
args="$*"
program() { while [ "$1" != -- ]; do shift; done; shift; "$@"; }
case "$args" in
  "version "*) ;;
  *podIP*) printf 127.0.0.2 ;;
  *"get pods"*) [[ $args == *"!=p "* ]] || { echo "stub kubectl: the list holds the pod itself" >&2; exit 1; }
    [ "$FAKE_PODS" != fail ] || exit 1; printf '%b' "$FAKE_PODS" ;;
  *"exec p "*) if [ -n "${FAKE_OWN:-}" ]; then echo "answering $FAKE_OWN silent"; else
    # the listing is this machine's: only this test's ports stay, or another process's stalled port decides a case
    for word in $(program "$@"); do [[ " answering silent $FAKE_MINE " != *" $word "* ]] || printf '%s ' "$word"; done; fi ;;
  *"exec bad "*) exit 1 ;;
  *"exec silent "*) ;;
  *"exec other "*|*"exec unready "*|*"exec leaving "*) # the program's own answer, less the ports the network keeps closed
    printf answering; for port in $(program "$@"); do [[ " $FAKE_REACHED " != *" $port "* ]] || printf ' %s' "$port"; done; echo ' silent' ;;
  *"exec cut "*) echo "answering $FAKE_REACHED" ;;
  *) echo "stub kubectl: unexpected $args" >&2; exit 1 ;;
esac
STUB
# kx's pauses between retries, counted and not waited for
printf '#!/bin/sh\necho x >> "%s/sleeps"\n' "$T" > "$T/bin/sleep"
chmod +x "$T/bin/kubectl" "$T/bin/sleep"
# two ports that answer on every address, and one on 127.0.0.1 alone
python3 -c '
import socket, time
s = [socket.create_server((host, 0)) for host in ("", "", "127.0.0.1")]
print(*(x.getsockname()[1] for x in s), flush=True)
time.sleep(600)' > "$T/ports" & listener=$!
for _ in $(seq 1 50); do [ -s "$T/ports" ] && break; sleep 0.1; done
read -r api vllm loopback < "$T/ports" || { echo "not ok the listeners did not start"; exit 1; }
sed "s/^API_PORT=.*/API_PORT=$api/" "$here/cluster.sh" > "$T/lib/cluster.sh"
cp "$here/../pod_ports_check.sh" "$T/"

case_is() {  # <name> <exit status> <pattern of the line> <the pods listed> <the ports that reach the other pod> [the pod's own ports]
  local out rc
  rm -f "$T/sleeps"
  out=$(env -i PATH="$T/bin:$PATH" HOME="$T" KUBECONFIG=/k NS=ns DEFAULT_NODE=n FAKE_PODS="$4" FAKE_REACHED="$5" FAKE_OWN="${6:-}" SECONDS="${started:-0}" \
    FAKE_MINE="$api $vllm $loopback ${stalled_port:-}" \
    "$T/pod_ports_check.sh" p 2> /dev/null); rc=$?
  # shellcheck disable=SC2053  # $3 is a pattern
  if [ "$rc" = "$2" ] && [[ $out == $3 ]]; then echo "ok $1"
  else echo "not ok $1: want $2 '$3', got $rc '$out'"; fails=1; fi
}
other='other True \n'
case_is "only the API port answers another pod" 0 "OK: *" "$other" "$api"
case_is "a port that answers another pod is named, and no other" 1 "EXPOSED: * port(s) $vllm beside *" "$other" "$api $vllm $loopback"
case_is "an API port that answers no other pod" 1 "CLOSED: *" "$other" ""
# a refused handshake once read as a closed port: a pod whose ports answer nobody passed on an open network
case_is "a pod whose other ports do not answer itself proves nothing" 2 "NOT CHECKED: *none to be kept closed" "$other" "$api" "$api"
case_is "an API port that does not answer its own pod" 2 "NOT CHECKED: *does not answer the pod itself" "$other" "$api" "$vllm"
case_is "no other pod" 2 "NOT CHECKED: *no ready pod*" "" "$api"
if [ ! -e "$T/sleeps" ]; then echo "ok   which is an answer, not a dropped call to retry"; else echo "not ok   which is an answer, not a dropped call to retry"; fails=1; fi
case_is "a list that fails is not a namespace without pods" 2 "NOT CHECKED: *could not be listed" fail "$api"
# the first two would answer: only their state in the list passes them over
case_is "a pod that is not ready is passed over" 0 "OK: p answers other *" "unready False \n$other" "$api"
case_is "a pod that is being deleted is passed over" 0 "OK: p answers other *" "leaving True 2026-12-22T00:00:00Z\n$other" "$api"
case_is "a pod that refuses the exec is passed over" 0 "OK: p answers other *" "bad True \n$other" "$api"
# the time the calls before it took once counted against asking, and a pod nobody asked was reported as failing
started=95 case_is "a slow start leaves the time to ask another pod" 0 "OK: *" "$other" "$api"
case_is "an exec whose answer is lost is no verdict" 2 "NOT CHECKED: *no exec worked on silent" 'silent True \n' "$api"
case_is "  nor is one whose answer is cut short" 2 "NOT CHECKED: *no exec worked on cut" 'cut True \n' "$api"
# a listener whose backlog is full drops the next handshake: its port once left the list, and the check said OK
python3 -c '
import socket, time
s = socket.socket(); s.bind(("", 0)); s.listen(0)
port = s.getsockname()[1]
waiting = [socket.socket() for _ in range(4)]
for w in waiting:
    w.setblocking(False); w.connect_ex(("127.0.0.1", port))
print(port, flush=True)
time.sleep(600)' > "$T/stalled" & stalled=$!
for _ in $(seq 1 50); do [ -s "$T/stalled" ] && break; sleep 0.1; done
stalled_port=$(cat "$T/stalled")
case_is "a port that stalls for its own pod is not taken as closed" 2 "NOT CHECKED: *port(s) $stalled_port listen and do not answer*" "$other" "$api"
case_is "  and does not hide another port that answers" 1 "EXPOSED: * port(s) $vllm beside *" "$other" "$api $vllm"
exit "$fails"
