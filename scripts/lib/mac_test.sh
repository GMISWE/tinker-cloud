#!/usr/bin/env bash
# shellcheck disable=SC2034  # MAC_HOST and MAC_DIR are set here for mac.sh to read
# Cases for scripts/lib/mac.sh and the deploy script's mac target, without a Mac: ssh is a stub that hands
# its joined words to a local shell, as sshd hands them to the login shell, and the boot command runs in a
# local directory whose `training` module records its environment. One line per case, `ok <case>` or
# `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/mac_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
# shellcheck source=scripts/lib/mac.sh
. "$here/mac.sh"
T=$(mktemp -d)
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
# ssh [-o <option>]... <host> <word>...: the words after the host, joined by spaces, run by a shell
ssh() {
  while [ "$1" = -o ]; do shift 2; done
  shift
  bash -c "$*"
}
MAC_HOST=mac

# catches: EX handing the script to ssh unquoted. The login shell then splits it and expands it before bash
# reads it: `bash -c` gets the first word as its script, and $HOME is the login shell's.
script='x="a  b"; printf "%s|" "$x" "$0"
echo second line'
case_is "EX hands bash the script as one word" "$(bash -c "$script")" "$(EX "$script")"

# --- the boot command, run against a stand-in for the Mac's directory ------------------------------------------
MAC_DIR="$T/mac-dir"
mkdir -p "$MAC_DIR/.venv/bin" "$MAC_DIR/tinker-cloud/training" "$MAC_DIR/tinker-cloud/scripts/lib"
# the state server's script: `start <dir>` prints a URL, or fails when NO_STATE is set
printf '%s\n' '[ -z "${NO_STATE:-}" ] || exit 1' 'echo "url-of-$1-$PWD/$2"' > "$MAC_DIR/tinker-cloud/scripts/lib/state_server.sh"
ln -s "$(command -v python3)" "$MAC_DIR/.venv/bin/python"
cat > "$MAC_DIR/tinker-cloud/training/__main__.py" <<'PY'
import os, signal, time
if os.environ.get("IGNORE_TERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open("env.tmp", "w") as f:
    f.write("".join(f"{k}={v}\n" for k, v in os.environ.items()) + f"cwd={os.getcwd()}\npid={os.getpid()}\n")
os.rename("env.tmp", "env")
time.sleep(60)
PY
server_pid=
# shellcheck disable=SC2329  # invoked by the trap
on_exit() { [ -z "$server_pid" ] || kill "$server_pid" 2> /dev/null; rm -rf "$T"; }
trap on_exit EXIT
EX "$(mac_server_boot mlx)"
for _ in $(seq 1 50); do [ -f "$MAC_DIR/env" ] && break; sleep 0.2; done
env_of() { sed -n "s/^$1=//p" "$MAC_DIR/env" 2> /dev/null; }
server_pid=$(env_of pid)
# catches: a boot without TRAINING_HOST. The server's default host is every interface, and the key is the
# public dev key.
case_is "the server listens on the loopback address only" 127.0.0.1 "$(env_of TRAINING_HOST)"
# catches: a port other than the one the health probe asks
case_is "  on the port the health probe asks" "$API_PORT" "$(env_of TRAINING_PORT)"
case_is "  with the backend the profile names" mlx "$(env_of TINKERCLOUD_BACKEND)"
# catches: data paths left relative, which the server would resolve against whatever directory it runs in
case_is "  with its metadata under the Mac's directory" "$MAC_DIR/data/metadata" "$(env_of METADATA_DIR)"
# catches: a server left to refuse its start, since nothing named the state server
case_is "  and the state server started under the same directory" "url-of-start-$MAC_DIR/data/state" "$(env_of TINKERCLOUD_STATE_URL)"
case_is "  and its checkpoints" "$MAC_DIR/data/checkpoints" "$(env_of TINKERCLOUD_CHECKPOINT_BASE)"
# catches: a boot that records no pid, or another process's. The next deploy's stop then leaves the server
# running, and refuses the deploy on its port.
case_is "the pid file names the server" "${server_pid:-none}" "$(cat "$MAC_DIR/server.pid")"

# --- the stop -------------------------------------------------------------------------------------------------------
API_PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
# a second server of the same shape in another directory, as another project or another MAC_DIR runs one
other=$T/other; mkdir -p "$other"; cp -r "$MAC_DIR/.venv" "$MAC_DIR/tinker-cloud" "$other/"
( cd "$other" && PYTHONPATH=$other/tinker-cloud exec .venv/bin/python -m training ) & other_pid=$!
for _ in $(seq 1 50); do [ -f "$other/env" ] && break; sleep 0.2; done
out=$(EX "$(mac_server_stop)" 2>&1); rc=$?
alive() { if kill -0 "$1" 2> /dev/null; then echo alive; else echo gone; fi; }
# catches: a stop by pattern (pkill), which ends every `python -m training` on a workstation
case_is "the stop ends the server the pid file names, and no other" "0 gone alive" "$rc $(alive "$server_pid") $(alive "$other_pid")"
# catches: a pid file left behind, which a later stop would read after the pid went to another process
case_is "  and removes the pid file" 0 "$(find "$MAC_DIR" -name server.pid | wc -l)"
# catches: a stop that trusts a stale pid file. After a restart of the Mac the pid can be any program's.
sleep 60 & stale=$!
echo "$stale" > "$MAC_DIR/server.pid"
out=$(EX "$(mac_server_stop)" 2>&1); rc=$?
case_is "a pid file that names no API server stops nothing" "0 alive" "$rc $(alive "$stale")"
kill "$stale" "$other_pid"
# catches: a stop that fails on a pid long gone, or leaves its file for a later stop to read
echo "$stale" > "$MAC_DIR/server.pid"; wait "$stale" 2> /dev/null
out=$(EX "$(mac_server_stop)" 2>&1); rc=$?
case_is "a pid file that names a dead process is removed" "0 0" "$rc $(find "$MAC_DIR" -name server.pid | wc -l)"
# catches: a stop that goes on, or forgets the pid, while the server it could not end still holds the port
rm "$MAC_DIR/env"
IGNORE_TERM=1 EX "$(mac_server_boot mlx)"
for _ in $(seq 1 50); do [ -f "$MAC_DIR/env" ] && break; sleep 0.2; done
server_pid=$(env_of pid)
out=$(EX "$(mac_server_stop)" 2>&1); rc=$?
case_is "a server that outlives TERM fails the stop and keeps its pid file" "1 1 $server_pid" \
  "$rc $(grep -c 'still runs' <<< "$out") $(cat "$MAC_DIR/server.pid" 2> /dev/null)"
kill -9 "$server_pid"; rm -f "$MAC_DIR/server.pid"
# catches: a deploy over a server no pid file names. Its boot fails on the port, and the health probe then
# reads 200 from the old server: "healthy" on code the deploy replaced under it.
python3 -m http.server --bind 127.0.0.1 "$API_PORT" > /dev/null 2>&1 & holder=$!
for _ in $(seq 1 50); do python3 -c 'import socket, sys; socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1)' "$API_PORT" 2> /dev/null && break; sleep 0.2; done
out=$(EX "$(mac_server_stop)" 2>&1); rc=$?
case_is "a port another process holds is refused" "1 1 alive" "$rc $(grep -c "port $API_PORT of this host answers" <<< "$out") $(alive "$holder")"
kill "$holder"
# catches: a probe that cannot run read as a free port. The deploy would then replace the code under a server
# it did not see.
mkdir "$T/nopy"; printf '#!/bin/sh\nexit 1\n' > "$T/nopy/python3"; chmod +x "$T/nopy/python3"
out=$(PATH=$T/nopy:$PATH EX "$(mac_server_stop)" 2>&1); rc=$?
case_is "a probe that cannot run fails the stop" "1 1" "$rc $(grep -c 'could not probe' <<< "$out")"

# catches: a boot that goes on when the state server did not start
out=$(NO_STATE=1 EX "$(mac_server_boot mlx)" 2>&1); rc=$?
case_is "a state server that does not start stops the boot" "1 0" "$rc $(find "$MAC_DIR" -name server.pid | wc -l)"
# catches: a boot that goes on after a failed cd and starts whatever .venv the home directory holds
MAC_DIR="$T/absent"
before=$(pgrep -f "$SERVER_PATTERN")
out=$(EX "$(mac_server_boot mlx)" 2>&1); rc=$?
case_is "a missing directory starts nothing" "1 $before" "$rc $(pgrep -f "$SERVER_PATTERN")"

# --- the setup: a host it refuses keeps its server ---------------------------------------------------------------
# catches: the stop running before the host is checked. A wrong MAC_HOST then loses its server to a deploy
# that goes no further. A stub uname names a host the check refuses, whatever machine runs this test.
mkdir "$T/bin"; printf '#!/bin/sh\necho Linux x86_64\n' > "$T/bin/uname"; chmod +x "$T/bin/uname"
MAC_DIR="$T/mac-dir"
calls=$T/calls; : > "$calls"
CP() { :; }
EX() { echo "$1" >> "$calls"; case "$1" in *setup_mac.sh*) PATH=$T/bin:$PATH bash -c "${1//\/tmp\/setup_mac.sh/$here/setup_mac.sh}" ;; esac; }
out=$(mac_setup "$here/setup_mac.sh" 2>&1); rc=$?
case_is "a host the setup refuses is not stopped" "1 0 1" "$rc $(grep -c server.pid "$calls") $(grep -c 'runs on an Apple Silicon Mac' <<< "$out")"
# catches: a deploy that goes on to replace the code under a server it could not stop
: > "$calls"
EX() { echo "$1" >> "$calls"; case "$1" in *setup_mac.sh*) ;; *) false ;; esac; }
out=$(mac_setup "$here/setup_mac.sh" 2>&1); rc=$?
case_is "a refused stop ends the deploy" "1 1" "$rc $(grep -c setup_mac.sh "$calls")"
# catches: a state server started before the stop, which a refused deploy then leaves on a workstation; and a Mac
# without valkey found out only after its server was stopped. The bundle's state_server.sh is a stand-in here.
printf '#!/bin/sh\necho Darwin arm64\n' > "$T/bin/uname"; printf '#!/bin/sh\n' > "$T/bin/uv"; chmod +x "$T/bin/uv"
mkdir -p "$T/bundle/tinker-cloud/scripts/lib"
printf '%s\n' 'echo "state_server $*" >> "$CALLS"; exit "${NO_VALKEY:-0}"' > "$T/bundle/tinker-cloud/scripts/lib/state_server.sh"
tar czf "$T/code.tar.gz" -C "$T/bundle" tinker-cloud
sed "s#/tmp/code.tar.gz#$T/code.tar.gz#" "$here/setup_mac.sh" > "$T/setup_mac.sh"
EX() {
  case "$1" in
    *"setup_mac.sh check") echo check >> "$calls"; HOME=$T CALLS=$calls PATH=$T/bin:$PATH bash -c "${1//\/tmp\/setup_mac.sh/$T/setup_mac.sh}" ;;
    *setup_mac.sh*) echo setup >> "$calls" ;;
    *) echo stop >> "$calls" ;;
  esac
}
: > "$calls"; mac_setup "$here/setup_mac.sh" > /dev/null 2>&1; rc=$?
case_is "a deploy checks the host, stops the server and replaces the code, and starts no state server" \
  "0 check state_server install stop setup" "$rc $(paste -sd' ' "$calls")"
: > "$calls"; NO_VALKEY=1 mac_setup "$here/setup_mac.sh" > /dev/null 2>&1; rc=$?
case_is "a Mac without valkey is refused before the stop" "1 check state_server install" "$rc $(paste -sd' ' "$calls")"

# --- what the deploy script refuses before it reaches a target ---------------------------------------------------
deploy=$here/../deploy_tinkercloud.sh
# catches: the mlx profile on a container target, which has no image to create
out=$(MAC_HOST=mac "$deploy" --profile mlx 2>&1); rc=$?
case_is "the mlx profile is refused off a Mac" "1 1" "$rc $(grep -c 'add --target mac' <<< "$out")"
# catches: a container profile on the mac target, whose setup installs the MLX list whatever the profile says
out=$(MAC_HOST=mac "$deploy" --profile nemo_rl --target mac 2>&1); rc=$?
case_is "a container profile is refused on a Mac" "1 1" "$rc $(grep -c 'takes --profile mlx only' <<< "$out")"
# catches: an unset MAC_HOST reaching scp as the host ":/tmp/code.tar.gz", a local copy that then "succeeds"
out=$(env -u MAC_HOST "$deploy" --profile mlx --target mac 2>&1); rc=$?
case_is "the mac target is refused without MAC_HOST" "1 1" "$rc $(grep -c 'needs MAC_HOST' <<< "$out")"
# catches: a directory with a space or a `~`, which the Mac's commands would split or put under a directory named `~`
# shellcheck disable=SC2088  # the literal tilde is the case
out=$(MAC_HOST=mac MAC_DIR='~/tc' "$deploy" --profile mlx --target mac 2>&1); rc=$?
case_is "a MAC_DIR outside plain characters is refused" "1 1" "$rc $(grep -c 'is not a plain' <<< "$out")"
# catches: a key file the operator gave and the Mac's server never reads, which then runs on the public dev key
out=$(MAC_HOST=mac API_KEY_FILE=$T/key "$deploy" --profile mlx --target mac 2>&1); rc=$?
case_is "the mac target is refused with an API key file" "1 1" "$rc $(grep -c 'takes the dev key only' <<< "$out")"

exit "$fails"
