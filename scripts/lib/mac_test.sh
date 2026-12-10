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
mkdir -p "$MAC_DIR/.venv/bin" "$MAC_DIR/tinker-cloud/training"
ln -s "$(command -v python3)" "$MAC_DIR/.venv/bin/python"
cat > "$MAC_DIR/tinker-cloud/training/__main__.py" <<'PY'
import os, time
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
case_is "  and its checkpoints" "$MAC_DIR/data/checkpoints" "$(env_of TINKERCLOUD_CHECKPOINT_BASE)"
# catches: a boot line SERVER_STOP's pattern does not match (a wrapper, `python -um training`). The next
# deploy's stop then finds no server, and a second one fails on the port after the code changed under the first.
case_is "the server is a process SERVER_STOP finds" 1 "$(pgrep -f "$SERVER_PATTERN" | grep -cx "${server_pid:-none}")"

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
case_is "a host the setup refuses is not stopped" "1 0 1" "$rc $(grep -c pkill "$calls") $(grep -c 'runs on an Apple Silicon Mac' <<< "$out")"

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
