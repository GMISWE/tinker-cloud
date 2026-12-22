# shellcheck shell=bash
# The mac target of deploy_tinkercloud.sh: an Apple Silicon Mac reached over ssh (MAC_HOST), with no container.
# The code, the uv venv, the data and the server's log live in one directory there (MAC_DIR, relative to the
# ssh user's home or absolute); lib/setup_mac.sh builds it. The deploy script refuses a MAC_DIR outside plain
# [A-Za-z0-9_./-] characters, so the commands here name it bare.
#
# Reads MAC_HOST and MAC_DIR, and API_PORT, DEV_API_KEY and SERVER_PATTERN of lib/cluster.sh.

CP() { scp -q -o BatchMode=yes "$1" "$MAC_HOST:$2"; }
# ssh joins its words and hands them to the Mac's login shell (zsh); %q keeps the script one word for bash there
EX() { ssh -o BatchMode=yes "$MAC_HOST" "bash -c $(printf '%q' "$1")" < /dev/null; }
# The exit is dropped, as the other targets' EX_TIMEOUT drops it: the health probe judges a boot.
EX_TIMEOUT() { timeout "$1" ssh -o BatchMode=yes "$MAC_HOST" "bash -c $(printf '%q' "$2")" < /dev/null || true; }

# mac_setup <setup_mac.sh>: stops a running server, then replaces the code and brings the venv up to date.
# The deploy copied the bundle to /tmp/code.tar.gz before this. A host the setup refuses (not an Apple
# Silicon Mac, no uv, no python3, a state server that does not start) is refused before the stop: its server, if it
# runs one, keeps running. A stop that is refused leaves the state server up, for the API server may still use it.
mac_setup() {
  CP "$1" /tmp/setup_mac.sh \
    && EX "MAC_DIR=$MAC_DIR bash /tmp/setup_mac.sh check" \
    && { EX "$(mac_server_stop)" || {
      echo "ERROR: the deploy stopped here; the state server (Valkey) of $MAC_DIR/data/state still runs. If no API server of $MAC_DIR runs, end it on the Mac, from the home directory: tar xzOf /tmp/code.tar.gz tinker-cloud/scripts/lib/state_server.sh | bash -s stop $MAC_DIR/data/state"; false; }; } \
    && EX "MAC_DIR=$MAC_DIR bash /tmp/setup_mac.sh"
}

# mac_server_boot <backend>: prints the command that starts the API server detached, its log in
# MAC_DIR/server.log. The server listens on 127.0.0.1 only and takes the dev key: nothing on a Mac stands
# between a port and the network, and no operator key file exists there.
mac_server_boot() {
  printf '%s\n' \
    "cd $MAC_DIR || exit 1" \
    'TINKERCLOUD_STATE_URL=$(bash tinker-cloud/scripts/lib/state_server.sh start data/state) || exit 1; export TINKERCLOUD_STATE_URL' \
    "export TRAINING_HOST=127.0.0.1 TRAINING_PORT=$API_PORT TINKERCLOUD_BACKEND=$(printf '%q' "$1")" \
    "export TINKER_API_KEY=$DEV_API_KEY METADATA_DIR=\$PWD/data/metadata TINKERCLOUD_CHECKPOINT_BASE=\$PWD/data/checkpoints" \
    "export PYTHONPATH=\$PWD/tinker-cloud PYTHONUNBUFFERED=1" \
    "nohup .venv/bin/python -m training > server.log 2>&1 < /dev/null &" \
    'echo $! > server.pid'
}

# mac_server_stop: prints the command that stops the server this deployment booted, the one MAC_DIR/server.pid
# names, and fails unless the port is then free. A Mac is a workstation: lib/cluster.sh's SERVER_STOP would
# stop every `python -m training` on it, another project's and another MAC_DIR's too. (Another MAC_DIR's server
# holds the same port, so a deploy beside it is refused until its owner stops it.) A pid file that names
# a process that is no API server (the Mac restarted and the pid went to another program) stops nothing. A server
# no pid file names (started by hand, or by a deploy older than the pid file) is refused, not stopped:
# the new server could not take its port, and the health probe would read the old one's answer.
mac_server_stop() {
  printf 'dir=%q port=%q pattern=%q\n' "$MAC_DIR" "$API_PORT" "$SERVER_PATTERN"
  cat <<'EOF'
if [ -f "$dir/server.pid" ]; then
  pid=$(cat "$dir/server.pid")
  if ps -p "$pid" -o command= | grep -Eq "$pattern"; then
    kill "$pid"
    for _ in $(seq 1 20); do kill -0 "$pid" 2> /dev/null || break; sleep 0.5; done
    if kill -0 "$pid" 2> /dev/null; then echo "ERROR: the API server (pid $pid) still runs 10 s after TERM"; exit 1; fi
  fi
  rm -f "$dir/server.pid"
fi
# every address `localhost` has: the health probe asks localhost, which is ::1 before 127.0.0.1 on a Mac
state=$(python3 - "$port" <<'PY'
import socket, sys
port = int(sys.argv[1])
state = "closed"
for family, kind, proto, _, address in socket.getaddrinfo("localhost", port, type=socket.SOCK_STREAM):
    with socket.socket(family, kind, proto) as s:
        s.settimeout(2)
        if s.connect_ex(address) == 0:
            state = "open"
print(state)
PY
)
case "$state" in
  closed) ;;
  open)
    echo "ERROR: port $port of this host answers, and $dir/server.pid names no server that holds it. Stop that process first (lsof -nP -iTCP:$port -sTCP:LISTEN names it; a deployment in another directory stops with: kill \$(cat <its directory>/server.pid))"
    exit 1 ;;
  *) echo "ERROR: could not probe port $port of this host (python3 printed '$state')"; exit 1 ;;
esac
EOF
}
