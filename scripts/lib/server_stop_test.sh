#!/usr/bin/env bash
# Cases for refuse_other_servers of scripts/lib/cluster.sh, run against real processes: a server on API_PORT passes, one
# on another port (somebody's run) or one that cannot be read is refused. A server here is `python3 -m training` of a
# module that only waits. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any is not ok.
#
#   scripts/lib/server_stop_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); fails=0; pids=()
trap 'kill "${pids[@]}" 2> /dev/null; rm -rf "$T"' EXIT
ln -s "$(command -v python3)" "$T/python3"
printf 'import ctypes, sys, time\nif "--undumpable" in sys.argv: ctypes.CDLL(None).prctl(4, 0)\ntime.sleep(300)\n' > "$T/training.py"
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
refused() {  # [STOP_OTHER_SERVERS]: the exit status, with a pattern that only this test's servers match
  STOP_OTHER_SERVERS=${1:-0} KUBECONFIG=/k NS=ns DEFAULT_NODE=n bash -c '. "$1/cluster.sh"
    EX() { bash -c "${1//"$SERVER_PATTERN"/$pattern}"; }; pattern=$2; refuse_other_servers' _ "$here" "^$T/python3 -m training" > "$T/out" 2>&1
  echo $?
}
serve() {  # <TRAINING_PORT, or - for none> [server arguments]: a server process, its pid in $server
  local port=$1; shift
  # from $T: `-m` looks in the current directory first, and the repository has a real training package
  if [ "$port" = - ]; then (cd "$T" && unset TRAINING_PORT && exec "$T/python3" -m training "$@") &
  else (cd "$T" && TRAINING_PORT=$port exec "$T/python3" -m training "$@") & fi
  server=$!; pids+=("$server")
  for _ in $(seq 50); do pgrep -f "^$T/python3 -m training" | grep -qx "$server" && return; sleep 0.1; done
  echo "not ok the test's server did not start"; exit 1
}
end() { kill "$server"; wait "$server" 2> /dev/null; }

case_is "no server passes" 0 "$(refused)"
serve -; case_is "one without a port listens on the default: passes" 0 "$(refused)"; end
serve 8001 --port 8000; case_is "--port wins over TRAINING_PORT: passes" 0 "$(refused)"; end
serve 8000
case_is "the server on API_PORT passes" 0 "$(refused)"
serve 8001
case_is "TRAINING_PORT=8001 beside it: refused" 1 "$(refused)"
case_is "  the refusal names its pid and port, and only it" "pid $server on port 8001" "$(grep -o 'pid .*' "$T/out")"
case_is "  STOP_OTHER_SERVERS=1 passes" 0 "$(refused 1)"; end
serve - --port 8001; case_is "--port 8001: refused" 1 "$(refused)"; end
serve 8000 --port=8001; case_is "--port=8001 over TRAINING_PORT=8000: refused" 1 "$(refused)"; end
# prctl(PR_SET_DUMPABLE, 0): the kernel then gives /proc/<pid>/environ to root only
serve 8000 --undumpable; sleep 1
if [ "$(id -u)" = 0 ]; then echo "ok one that cannot be read: not run as root"
else case_is "one that cannot be read: refused" "1 1" "$(refused) $(grep -c "pid $server, which could not be read" "$T/out")"; fi
exit "$fails"
