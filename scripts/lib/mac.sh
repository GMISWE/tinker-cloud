# shellcheck shell=bash
# The mac target of deploy_tinkercloud.sh: an Apple Silicon Mac reached over ssh (MAC_HOST), with no container.
# The code, the uv venv, the data and the server's log live in one directory there (MAC_DIR, relative to the
# ssh user's home or absolute); lib/setup_mac.sh builds it. The deploy script refuses a MAC_DIR outside plain
# [A-Za-z0-9_./-] characters, so the commands here name it bare.
#
# Reads MAC_HOST and MAC_DIR, and API_PORT, DEV_API_KEY and SERVER_STOP of lib/cluster.sh.

CP() { scp -q -o BatchMode=yes "$1" "$MAC_HOST:$2"; }
# ssh joins its words and hands them to the Mac's login shell (zsh); %q keeps the script one word for bash there
EX() { ssh -o BatchMode=yes "$MAC_HOST" "bash -c $(printf '%q' "$1")" < /dev/null; }
# The exit is dropped, as the other targets' EX_TIMEOUT drops it: the health probe judges a boot.
EX_TIMEOUT() { timeout "$1" ssh -o BatchMode=yes "$MAC_HOST" "bash -c $(printf '%q' "$2")" < /dev/null || true; }

# mac_setup <setup_mac.sh>: stops a running server, then replaces the code and brings the venv up to date.
# The deploy copied the bundle to /tmp/code.tar.gz before this. A host the setup refuses (not an Apple
# Silicon Mac, no uv, no python3) is refused before the stop: its server, if it runs one, keeps running.
mac_setup() {
  CP "$1" /tmp/setup_mac.sh \
    && EX "MAC_DIR=$MAC_DIR bash /tmp/setup_mac.sh check" \
    && EX "$SERVER_STOP" \
    && EX "MAC_DIR=$MAC_DIR bash /tmp/setup_mac.sh"
}

# mac_server_boot <backend>: prints the command that starts the API server detached, its log in
# MAC_DIR/server.log. The server listens on 127.0.0.1 only and takes the dev key: nothing on a Mac stands
# between a port and the network, and no operator key file exists there.
mac_server_boot() {
  printf '%s\n' \
    "cd $MAC_DIR || exit 1" \
    "export TRAINING_HOST=127.0.0.1 TRAINING_PORT=$API_PORT TINKERCLOUD_BACKEND=$(printf '%q' "$1")" \
    "export TINKER_API_KEY=$DEV_API_KEY METADATA_DIR=\$PWD/data/metadata TINKERCLOUD_CHECKPOINT_BASE=\$PWD/data/checkpoints" \
    "export PYTHONPATH=\$PWD/tinker-cloud PYTHONUNBUFFERED=1" \
    "nohup .venv/bin/python -m training > server.log 2>&1 < /dev/null &"
}
