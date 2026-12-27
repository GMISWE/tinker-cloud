# shellcheck shell=bash
# Cluster settings shared by every script that drives a pod. They name one site, so the repository holds none:
# KUBECONFIG, NS and DEFAULT_NODE come from the environment or, for one the environment leaves unset, from the
# site file, TINKERCLOUD_SITE (default ~/.config/tinkercloud/site.env; shell assignments, as in a .pin file).
# KUBECONFIG or NS found in neither stops the script that sources this file, unless it sources it with
# CLUSTER_SETTINGS_LATER=1 and calls require_cluster_settings itself before it reaches a cluster (the deploy script,
# whose other targets use none). DEFAULT_NODE may stay empty: a script that reads it checks it there. Two more
# are optional and read the same way: TUNNEL_HINT, the command that restores the API server's tunnel, and
# HF_CACHE_HOSTPATH, the host directory the deploy mounts as a pod's HF cache; set to the empty string in the
# environment, it means no cache, whatever the site file says. Every other value is fixed here.
_site="${TINKERCLOUD_SITE:-$HOME/.config/tinkercloud/site.env}"
[ -z "${TINKERCLOUD_SITE:-}" ] || [ -f "$_site" ] || { echo "ERROR: TINKERCLOUD_SITE=$_site does not exist" >&2; exit 2; }
# the site file runs once, in a bash of its own under -eu (a subshell left of || would ignore its -e), with only its
# own values for the five settings; what it prints goes to stderr, so stdout holds the five values, one a line, and
# an end line
if [ -f "$_site" ]; then
  # shellcheck disable=SC2016  # expanded by the inner bash
  _site_out=$(env -u KUBECONFIG -u NS -u DEFAULT_NODE -u TUNNEL_HINT -u HF_CACHE_HOSTPATH bash -euc '. "$1" >&2
    printf "%s\n" "${KUBECONFIG-}" "${NS-}" "${DEFAULT_NODE-}" "${TUNNEL_HINT-}" "${HF_CACHE_HOSTPATH-}" end' _ "$_site") \
    || { echo "ERROR: the site file $_site failed (its error is above)" >&2; exit 2; }
  mapfile -t _site_values <<< "$_site_out"
  [ "${#_site_values[@]}" = 6 ] && [ "${_site_values[5]}" = end ] \
    || { echo "ERROR: the site file $_site gives a setting that spans lines" >&2; exit 2; }
  _i=0
  for _var in KUBECONFIG NS DEFAULT_NODE TUNNEL_HINT HF_CACHE_HOSTPATH; do
    # an empty HF_CACHE_HOSTPATH is a value (no cache); an empty one of the others is no setting
    [ -n "${!_var:-}" ] || { [ "$_var" = HF_CACHE_HOSTPATH ] && [ -n "${!_var+set}" ]; } || printf -v "$_var" '%s' "${_site_values[_i]:-}"
    _i=$((_i + 1))
  done
  unset _site_out _site_values _i
fi
unset _var
# defined, empty when unset, so a script that defers the check can read them under set -u
KUBECONFIG=${KUBECONFIG:-} NS=${NS:-} DEFAULT_NODE=${DEFAULT_NODE:-} HF_CACHE_HOSTPATH=${HF_CACHE_HOSTPATH:-}
CLUSTER_SITE_FILE=$_site
unset _site
export KUBECONFIG
require_cluster_settings() {
  local var
  for var in KUBECONFIG NS; do
    [ -n "${!var:-}" ] || { echo "ERROR: $var is not set: export it, or set it in $CLUSTER_SITE_FILE (scripts/lib/cluster.sh)" >&2; exit 2; }
  done
}
[ "${CLUSTER_SETTINGS_LATER:-}" = 1 ] || require_cluster_settings
# Pod label naming a pod's trust domain: its NetworkPolicy admits, on every port, the pods
# that carry the same value. A single-pod deploy gives it the pod's own name.
# shellcheck disable=SC2034  # read by the scripts that source this file
TRUST_DOMAIN_LABEL=tinkercloud.trust-domain

# The API server sits behind an ssh tunnel. A refused connection means the
# tunnel is down and no retry can help; any other failure (TLS or i/o timeout)
# is a control-plane drop that the caller's retries are for.
require_tunnel() {
  local out
  out=$(kubectl version --request-timeout=5s 2>&1) && return 0
  case "$out" in
    *refused*) echo "kubectl: connection refused under $KUBECONFIG; restore the tunnel first${TUNNEL_HINT:+: $TUNNEL_HINT}" >&2; exit 2 ;;
  esac
  return 0
}

# kubectl helpers every pod script shares (pod-ops: every exec is droppable).
# kx: any kubectl verb, retried on control-plane drops; each try is bounded by
# KX_TIMEOUT seconds (default 600). EX: one exec of a bash string on $POD, no
# retry (a launch retried on rc double-launches); EX_TIMEOUT bounds that exec
# and treats the timeout as no verdict. Callers set POD before the first call.
kx() {
  local i; for i in 1 2 3 4; do
    if timeout "${KX_TIMEOUT:-600}" kubectl -n "$NS" "$@"; then return 0; fi
    echo "  kubectl retry $i" >&2; sleep 5
  done; return 1
}
EX() { kubectl -n "$NS" exec "$POD" -- bash -c "$(pod_cmd "$1")"; }
EX_TIMEOUT() { timeout "$1" kubectl -n "$NS" exec "$POD" -- bash -c "$(pod_cmd "$2")" || true; }
# EX_STDIN: EX with this shell's stdin as the pod command's, so a pod command can create a file
# from it under its own umask. A copy (`kubectl cp`) gives the pod file the local file's mode: a
# 644 local file arrived as 644 and a 600 one as 600 (read on a pod, 2026-11-16).
EX_STDIN() { kubectl -n "$NS" exec -i "$POD" -- bash -c "$(pod_cmd "$1")"; }
# secret_write <local file> <pod file> [notice]: writes the local file's bytes to the pod file,
# owner-only and in one rename; prints <notice> when a file was there. A write that leaves no
# bytes fails and keeps the old file. EX_STDIN is the caller's transport.
secret_write() {
  EX_STDIN "[ ! -e $2 ] || kept=1
(umask 077; rm -f $2.new; cat > $2.new) && [ -s $2.new ] && mv $2.new $2 || { echo 'ERROR: could not write $2'; rm -f $2.new; exit 1; }
[ -z \"\$kept\" ] || [ -z '${3:-}' ] || echo '    ${3:-}'" < "$1"
}
# wait_rc <rc file> <pgrep -f pattern> <seconds>: wait for a detached run on $POD that writes its
# exit status to <rc file> as its last act. Prints the status and returns 0 once the file holds
# one. Returns 1 when the file is absent and no process matches the pattern: the run was killed and
# will never write it (a loop that waited on the file alone once polled for 11 hours). Returns 2
# after <seconds>. The caller brackets a character of the pattern (`prob[e].py`), so the pattern
# cannot match the exec that carries it. WAIT_RC_POLL is the seconds between polls (default 15).
wait_rc() {
  local file=$1 pattern=$2 deadline=$((SECONDS + $3)) state
  # the run writes the file right after its process ends: a second read covers that gap
  local poll="cat $file 2>/dev/null || { pgrep -f '$pattern' > /dev/null && echo running; } || { sleep 2; cat $file 2>/dev/null; } || echo gone"
  while [ $SECONDS -lt $deadline ]; do
    state=$(EX "$poll") || state=running   # a dropped exec is no verdict
    case $state in
      running) sleep "${WAIT_RC_POLL:-15}" ;;
      gone) echo "wait_rc: no process matches '$pattern' and $file is absent: the run ended without a status" >&2; return 1 ;;
      *) echo "$state"; return 0 ;;
    esac
  done
  echo "wait_rc: $file is absent after $3 s and the run still matches '$pattern'" >&2; return 2
}
# shellcheck disable=SC2034  # read by the deploy and pod_rotate_server.sh
SETUP_RUN=tinkercloud_setup   # the deploy's in-container setup, as an EX_LONG name
# EX_LONG <name> <seconds> <command>: EX for a command of minutes. It runs detached on $POD, so a dropped exec
# does not end it; its output prints when it ends, and until then is in /tmp/<name>.log there. Returns the
# command's status. ex_long_idle <name> fails while such a run is alive: call it before touching what the run reads.
ex_long_idle() {
  local alive; alive=$(EX "pgrep -f '/tmp/$1[.]run' > /dev/null && echo yes || echo no") || return 1
  [ "$alive" = no ] || { echo "ERROR: a $1 run is still alive on $POD (its output: /tmp/$1.log there); wait for it" >&2; return 1; }
}
EX_LONG() {
  local run=/tmp/$1 status
  ex_long_idle "$1" && EX_STDIN "rm -f $run.rc && cat > $run.run" <<< "$3" || return 1
  EX "setsid nohup bash -c 'bash $run.run; echo \$? > $run.rc.tmp; mv $run.rc.tmp $run.rc' > $run.log 2>&1 < /dev/null &" || true   # wait_rc tells
  status=$(wait_rc "$run.rc" "${run}[.]run" "$2") || status=1
  EX "cat $run.log" || echo "    (the exec that reads $run.log failed; the run's status is $status)" >&2
  return "$status"
}

# Ray is members-only: every Ray process of a deployment runs in token mode with the one
# token file below (owner-only, never on a command line). This block is the one place that
# knows the file, the mode, how an exec helper's command gets them and how a head starts.
RAY_AUTH_TOKEN_FILE=/data/ray_auth_token
RAY_AUTH_EXPORT="export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$RAY_AUTH_TOKEN_FILE"
# Prefixed to every command the exec helpers here and in the deploy run: a pod that holds the
# token runs its Ray clients (ray status, the server, drivers) in token mode. Without the file
# they run without a token, which is right only while the head is absent or open (an earlier
# deploy's); a token-mode head without its file reads as `unusable` below and stops the deploy.
# pod_pytest.sh's runs carry no token: the CPU suites start no Ray, and the GPU suites run with
# the deployed head stopped.
RAY_AUTH_PRELUDE="[ -s $RAY_AUTH_TOKEN_FILE ] && $RAY_AUTH_EXPORT;"
# pod_cmd <command>: the command as every exec helper runs it on a pod.
pod_cmd() { printf '%s %s' "$RAY_AUTH_PRELUDE" "$1"; }
# The port `ray start` gives its Ray Client server when none is named.
RAY_CLIENT_PORT=10001
# The RAY_ADDRESS every backend's server takes: a driver on the pod's node, never a Ray Client.
RAY_DRIVER_ADDRESS=auto
# The API server's port: each boot exports it as TRAINING_PORT; the container, the NetworkPolicy
# and the health checks read it here.
API_PORT=8000
# The API server's process as `pgrep -f`/`pkill -f` (ERE) match it: a command line that starts with
# a python of any name or path, with single-token interpreter flags (`-u`, `-Xdev`), running
# `-m training` with or without arguments. The anchor leaves out the `bash -c "... python3 -m
# training ..."` launcher, which stays alive as the server's parent, and every pgrep, pkill or
# shell whose command line holds the pattern.
SERVER_PATTERN='^([^ ]*/)?python[0-9.]*( -[^ ]+)* -m training( |$)'
# The pod command that stops the API server, if one runs, and fails unless none runs after it.
# pkill's exit cannot tell the cases apart (1 is both "nothing matched" and "a match could not be
# signalled"), so the check is pgrep after the wait: 1 (nothing matches) passes; 0 (a server
# outlived the TERM) or 2 (a bad pattern) fails.
# shellcheck disable=SC2034  # read by the scripts that source this file
SERVER_STOP="pkill -f '$SERVER_PATTERN'; sleep 8; pgrep -f '$SERVER_PATTERN' > /dev/null; [ \$? -eq 1 ] || { echo 'ERROR: an API server still runs after pkill, or pgrep failed'; exit 1; }"
# SERVER_STOP ends every server of the target, somebody's run on a port of its own too. This pod command lists
# those servers and fails when there is one. A server's port is its --port, else its TRAINING_PORT, else
# the default, API_PORT; one whose process cannot be read is listed.
SERVER_OTHERS_CHECK=$(cat <<EOF
others=\$(for p in \$(pgrep -f '$SERVER_PATTERN'); do
  if args=\$(tr '\\0' '\\n' < /proc/\$p/cmdline) && vars=\$(tr '\\0' '\\n' < /proc/\$p/environ); then
    port=\$(printf '%s\\n' "\$args" | sed -n -e '/^--port\$/{n;p;}' -e 's/^--port=//p' | tail -n 1)
    [ -n "\$port" ] || port=\$(printf '%s\\n' "\$vars" | sed -n 's/^TRAINING_PORT=//p')
    [ "\${port:-$API_PORT}" = $API_PORT ] || echo "pid \$p on port \$port"
  elif [ -e /proc/\$p ]; then echo "pid \$p, which could not be read"; fi
done 2> /dev/null)
[ -z "\$others" ] || { echo "ERROR: another server runs here, nothing was stopped: \$others"; exit 1; }
EOF
)
# refuse_other_servers: for a script that will run SERVER_STOP; call it before the script's first write to the target.
refuse_other_servers() {
  [ "${STOP_OTHER_SERVERS:-0}" = 1 ] || EX "$SERVER_OTHERS_CHECK" || {
    echo "ERROR: refused, see above, or the exec failed. Its owner stops that server, or STOP_OTHER_SERVERS=1 stops it too" >&2; exit 1; }
}
# The HF token file on a pod, and the pod command that fails unless it is non-empty. It also makes
# the file owner-only: one that an earlier deploy copied carries its local mode. The deploy
# and the rotate run it before they stop the running server, since a refusal inside the boot exec
# cannot fail its caller (EX_TIMEOUT). The boot command runs it again, so a caller that skips
# that check still starts no server without a token.
HF_TOKEN_POD_FILE=/tmp/hf_token.txt
HF_TOKEN_CHECK="[ -s $HF_TOKEN_POD_FILE ] && chmod 600 $HF_TOKEN_POD_FILE || { echo 'ERROR: $HF_TOKEN_POD_FILE is empty or missing'; exit 1; }"
# The API key. A deployment runs on the public dev key unless its operator gives a key as a local
# file (API_KEY_FILE on the deploy and the rotate). The key then lives in the pod file below,
# owner-only, and later boots keep it. It is never a KEY=VAL: that would put it on kubectl's
# command line. This block is the one place in the scripts that knows the path.
# The file is the only record that a target has an operator key. A target recreated on an empty
# /data has none and boots on the dev key: give API_KEY_FILE again with that deploy.
# DEV_API_KEY is training/config.py's value. The key file takes that module's comma list and is
# stricter than its split_csv_setting: whitespace and an empty entry are refused, not stripped.
DEV_API_KEY=tml-dev-key
API_KEY_POD_FILE=/data/tinkercloud_api_key
# What an operator key is, as one shell test over $api_key that this shell and the pod both run.
# shellcheck disable=SC2016  # $api_key is the reader's variable
API_KEY_VALID='[[ $api_key =~ ^[^[:space:]]+$ && ",$api_key," != *,,* && ",$api_key," != *,'"$DEV_API_KEY"',* ]]'
API_KEY_RULE="one line without whitespace, no empty entry in a comma list, not the dev key"
# The pod command that sets api_key to the key the next boot takes and prints its source; it
# fails on a key file that holds no operator key. server_boot's command runs it and exports
# TINKER_API_KEY from api_key; api_key_ready runs it for its verdict alone.
API_KEY_RESOLVE="if [ -e $API_KEY_POD_FILE ]; then
  api_key=\$(cat $API_KEY_POD_FILE) && $API_KEY_VALID || { echo 'ERROR: $API_KEY_POD_FILE holds no operator key ($API_KEY_RULE)'; exit 1; }
  echo '    API key: the operator key in $API_KEY_POD_FILE'
else api_key=$DEV_API_KEY; echo '    API key: the dev key (no $API_KEY_POD_FILE)'; fi"
# api_key_file_check <local file>: refuses, on stderr, a file that holds no operator key.
api_key_file_check() {
  local api_key
  [ -s "$1" ] || { echo "ERROR: API_KEY_FILE '$1' is missing or empty" >&2; return 1; }
  # shellcheck disable=SC2034  # API_KEY_VALID reads it
  api_key=$(cat "$1")
  eval "$API_KEY_VALID" || { echo "ERROR: API_KEY_FILE '$1' holds no operator key ($API_KEY_RULE)" >&2; return 1; }
}
# api_key_ready [local file]: the key step before a running server is stopped. With a file:
# checks it, then writes it to the pod file (secret_write), saying so when it replaced a kept
# key. Without one: fails unless the pod's own state gives a key.
# Call it last before the stop: with a file it replaces the key the next boot takes, so a stop
# that then fails leaves the old server on the old key and the pod file on the new one.
api_key_ready() {
  if [ -z "${1:-}" ]; then EX "$API_KEY_RESOLVE"; return; fi
  api_key_file_check "$1" || return 1
  secret_write "$1" "$API_KEY_POD_FILE" "replaced the API key kept in $API_KEY_POD_FILE"
}
# Where a pod or container keeps the state server's data and socket, and its script (setup_container.sh puts it there).
STATE_DIR=/data/state
STATE_SERVER=/app/scripts/lib/state_server.sh
# The variables every server boot exports, in order (server_boot's case table holds each value).
SERVER_BOOT_KEYS=" PYTHONPATH NUM_GPUS RAY_ADDRESS TRAINING_PORT HF_TOKEN HF_HOME TINKER_API_KEY TINKERCLOUD_BACKEND TINKERCLOUD_STATE_URL ALLOW_PARTIAL_BATCHES "
# The bound on the boot's exec: the command detaches the server and returns after `sleep 2`.
# shellcheck disable=SC2034  # read by the scripts that source this file
SERVER_BOOT_TIMEOUT=30
# server_boot <gpus> <backend> <log> [KEY=VAL ...]: prints the pod command that starts the API
# server detached, with SERVER_BOOT_KEYS set and then each KEY=VAL quoted with %q, so a value
# reaches the server unchanged. A KEY=VAL replaces a default (named on stderr), except
# TRAINING_PORT, which is API_PORT above, and TINKER_API_KEY, which is the pod's key file or the dev
# key. Refused before anything is printed: TRAINING_PORT=..., TINKER_API_KEY=..., TINKERCLOUD_STATE_URL=...,
# an argument that is not a plain KEY=VAL, and a <log> that is not an absolute path of plain
# [A-Za-z0-9_./-] characters (callers read the log by its bare path). Run it under EX_TIMEOUT
# $SERVER_BOOT_TIMEOUT and judge the launch by a fresh probe: EX_TIMEOUT drops the exec's exit.
server_boot() {
  local gpus=$1 backend=$2 log=$3 kv key val cmd="$HF_TOKEN_CHECK"$'\n'"$API_KEY_RESOLVE"$'\n'
  shift 3
  # the caller started it before it stopped the old API server, where a failure counts; here it only names the URL
  cmd+="state_url=\$(bash $STATE_SERVER start $STATE_DIR) || exit 1"$'\n'
  [[ "$log" =~ ^/[A-Za-z0-9_./-]+$ ]] || { echo "ERROR: log path '$log' is not an absolute plain [A-Za-z0-9_./-] path" >&2; return 1; }
  for key in $SERVER_BOOT_KEYS; do
    case "$key" in
      PYTHONPATH) val=/app ;;
      NUM_GPUS) val=$(printf '%q' "$gpus") ;;
      RAY_ADDRESS) val=$RAY_DRIVER_ADDRESS ;;
      TRAINING_PORT) val=$API_PORT ;;
      HF_TOKEN) val="\$(cat $HF_TOKEN_POD_FILE)" ;;
      HF_HOME) val=/data/.cache/huggingface ;;
      TINKER_API_KEY) val=\$api_key ;;
      TINKERCLOUD_BACKEND) val=$(printf '%q' "$backend") ;;
      TINKERCLOUD_STATE_URL) val=\$state_url ;;
      ALLOW_PARTIAL_BATCHES) val=true ;;
      *) echo "ERROR: SERVER_BOOT_KEYS names $key, which has no default" >&2; return 1 ;;
    esac
    cmd+="export $key=$val"$'\n'
  done
  for kv in "$@"; do
    key=${kv%%=*}
    if [[ "$kv" != *=* || ! "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "ERROR: '$kv' is not a plain KEY=VAL" >&2; return 1
    fi
    if [ "$key" = TRAINING_PORT ]; then
      echo "ERROR: '$kv': the port is API_PORT in lib/cluster.sh, not a KEY=VAL" >&2; return 1
    fi
    if [ "$key" = TINKERCLOUD_STATE_URL ]; then
      echo "ERROR: TINKERCLOUD_STATE_URL as KEY=VAL: the server uses the state server of its own pod or container" >&2; return 1
    fi
    if [ "$key" = TINKER_API_KEY ]; then
      echo "ERROR: TINKER_API_KEY is no KEY=VAL (it would be on a command line): give the key as API_KEY_FILE=<file>" >&2; return 1
    fi
    [[ "$SERVER_BOOT_KEYS" == *" $key "* ]] && echo "==> $key=... replaces the default $key" >&2
    cmd+="export $key=$(printf '%q' "${kv#*=}")"$'\n'
  done
  printf '%s\n' \
    "$cmd" \
    "cd /app && setsid nohup python3 -m training > $log 2>&1 < /dev/null &" \
    "sleep 2; echo LAUNCHED"
}
# The pod command that prints 200 when the server is ready: /health answers 200 and lists at least one
# engine, every one UP with no `error`. The gateway answers 200 with no engine registered, so the status alone says
# nothing about the engines. Otherwise it prints the status (000: nothing answers) or the engines' states.
# The program goes inside single quotes, so it holds none.
_HEALTH_READY=$(cat <<'PY'
import json, sys
body, _, code = sys.stdin.read().rpartition(" ")
if code != "200":
    print(code)
    sys.exit()
engines = json.loads(body)["engines"]
# an UP engine with an `error` accepts connections but did not answer its own /health in time
state = {e["name"]: e["state"] + ("(error)" if "error" in e else "") for e in engines}
up = bool(engines) and all(s == "UP" for s in state.values())
print(200 if up else "engines:" + ",".join(n + "=" + s for n, s in state.items()))
PY
)
# shellcheck disable=SC2034  # read by the scripts that source this file
SERVER_HEALTH="curl -s -w ' %{http_code}' --max-time 3 http://localhost:$API_PORT/health | python3 -c '$_HEALTH_READY'"

# The pod side of this pod's Ray head: `ray_head state`, `ray_head ensure <gpus>` or
# `ray_head recycle <gpus>`; `ray_head stop` stops whatever head runs and starts none.
# state prints one word: none (no live raylet), open (a head answers a client holding no token: an
# earlier deploy's), token (it refuses that client and answers one holding the token file), or a
# sentence starting `unusable` (a head runs that neither answers).
# ensure leaves a token head as it is, starts one where there is none, replaces an open one, and
# fails on anything else. recycle stops whatever head runs and starts a new one. Both fail
# unless the old head is gone after the stop.
# Starting makes the token when the pod has none, starts a token-mode head and stops its Ray
# Client server: `ray start` starts one whenever grpc imports, on port 10001 unless named, and
# refuses a port outside 1024-65535 (ray/_private/parameter.py, `RayParams._check_usage`), while the head starts it
# only for a non-zero port (ray/_private/node.py, `start_head_processes`). The deploy and rotate
# scripts make every backend's server a driver (RAY_DRIVER_ADDRESS), so none uses it (miles, verl
# and megatron_bridge are untested as drivers). A start fails unless the head started, the port is then
# closed, and the head answers a client holding the token.
read -r -d '' RAY_HEAD_SH <<'EOF' || true
set -uo pipefail
token_file=$1; auth_export=$2; client_port=$3; cmd=$4
with_token() ( eval "$auth_export"; "$@" )
fail() { echo "ERROR: $*"; exit 1; }
# only a raylet not in state Z counts: after `ray stop` on a pod whose PID 1 is `sleep infinity`,
# `ps -eo stat,comm` showed the stopped heads' raylet and gcs_server processes in state Z
live_raylet() { ps -C raylet -o stat= | grep -q '^[^Z]'; }
head_state() {
  local out
  if ! live_raylet; then echo none; return; fi
  if out=$(env -u RAY_AUTH_MODE -u RAY_AUTH_TOKEN_PATH -u RAY_AUTH_TOKEN ray status 2>&1); then echo open; return; fi
  if ! grep -qiE 'InvalidAuthToken|authentication token' <<< "$out"; then
    echo "unusable: ray status without the token failed for a reason other than auth: $(tail -1 <<< "$out")"; return
  fi
  if [ -s "$token_file" ] && with_token ray status > /dev/null 2>&1; then echo token
  else echo "unusable: a Ray head runs that refuses a client without the token, and $token_file does not open it"
  fi
}
stop_head() {
  local out
  out=$(ray stop --force 2>&1)
  for _ in 1 2 3 4 5 6 7 8 9 10; do live_raylet || { rm -rf /tmp/ray; return; }; sleep 1; done
  echo "$out" | tail -5; fail "a raylet still runs 10 s after ray stop"
}
start_head() {   # <gpus>
  local listen
  if [ ! -s "$token_file" ]; then
    (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$token_file") || fail "could not write $token_file"
    [ -s "$token_file" ] || fail "$token_file is empty after writing it"
  fi
  chmod 600 "$token_file" || fail "could not make $token_file owner-only"
  with_token ray start --head --num-gpus "$1" --disable-usage-stats > /tmp/ray_start.log 2>&1 < /dev/null \
    || { tail -20 /tmp/ray_start.log; fail "ray start failed"; }
  sleep 5
  pkill -f 'ray.util.client.serve[r]'
  sleep 1
  listen=$(ss -ltnH) || fail "ss failed, so the Ray Client port cannot be checked"
  if grep -qE ":${client_port}[[:space:]]" <<< "$listen"; then fail "the Ray Client server still listens on :$client_port"; fi
  with_token ray status > /dev/null 2>&1 || fail "the new head does not answer a client holding the token"
  echo started
}
case $cmd in
  state) head_state ;;
  ensure)
    state=$(head_state)
    case $state in
      token) echo "the head runs with token auth" ;;
      none) start_head "$5" ;;
      open) echo "replacing a Ray head that runs without token auth"; stop_head; start_head "$5" ;;
      *) fail "$state" ;;
    esac ;;
  recycle) stop_head; start_head "$5" ;;
  stop) stop_head ;;
  *) fail "ray_head takes state, ensure <gpus>, recycle <gpus> or stop, not '$cmd'" ;;
esac
EOF
# ray_head <command> [gpus]: the pod-side command line that runs RAY_HEAD_SH.
ray_head() { printf 'bash -c %q ray_head %q %q %q' "$RAY_HEAD_SH" "$RAY_AUTH_TOKEN_FILE" "$RAY_AUTH_EXPORT" "$RAY_CLIENT_PORT"; printf ' %q' "$@"; }

# require_server_env KEY=VAL ...: refuse unless the running API server on $POD has every
# KEY=VAL in its own environment (read from /proc, not from the boot command).
require_server_env() {
  local envs kv
  envs=$(EX "p=\$(pgrep -f '$SERVER_PATTERN' | head -1); [ -n \"\$p\" ] && tr '\0' '\n' < /proc/\$p/environ") \
    || { echo "ERROR: no API server running on $POD" >&2; exit 1; }
  for kv in "$@"; do
    grep -qx -- "$kv" <<< "$envs" || {
      echo "ERROR: the server on $POD lacks $kv (has: $(grep -- "^${kv%%=*}=" <<< "$envs" || echo unset))" >&2
      echo "  rotate it with that setting: scripts/pod_rotate_server.sh <log> $kv ..." >&2
      exit 1; }
  done
}

# worker_py <args>: the Megatron policy worker venv's python on $POD (where megatron.core/bridge import),
# stdout and stderr merged, minus the ~40 import-time warning lines (Apex, tvm_ffi, modelopt) every start prints;
# tracebacks pass through and the exit status is python's.
WORKER_PY="${WORKER_PY:-/opt/ray_venvs/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python}"
worker_py() {
  EX "PYTHONWARNINGS=ignore $WORKER_PY $* 2>&1 | grep -vE '^\\[WARNING\\] Field|registry\\.py:85|info = core\\._register|Tried to register an operator|Duplicate registration|^  warnings\\.warn'; exit \${PIPESTATUS[0]}"
}

# pod_log_errors <log on $POD>: the frames of our own code in that log, then its first exception and the four
# different ones that appear last (the last is often a consequence of one before), in the order they first
# appear, each after the frames that lead to it, five at most, whatever library they are in (the line that
# raised is often a library's); with Ray's escaped "\n" undone. A full traceback is ~40 KB of mostly library
# frames. An exception line starts its line (after an optional Ray "(actor pid=N) " prefix): a logged training
# sample quoting one does not.
pod_log_errors() {
  EX "python3 - '$1' <<'PYEOF'
import re, sys
s = open(sys.argv[1], errors='replace').read().replace('\\\\n', '\\n')
# colour codes, and the count Ray puts after a line that several workers wrote
s = re.sub(r'\\x1b\[[0-9;]*m| \[repeated \\d+x across cluster\][^\\n]*', '', s)
# an exception line may have no message (AssertionError). Ray's RayTaskError(ValueError): ray::... is a header:
# the worker's frames follow it, and the exception line that ends them is the one matched
exception = r'(?:[A-Za-z_][\\w.]*)?(?:Error|Exception|Interrupt)(?:: [^\\n]{0,300}|\$)'
found = list(re.finditer(r'(?m)^(\([^)\\n]*\) )?' + exception, s))
if not found:
    sys.exit()
ours = re.findall(r'File \"([^\"]*(?:/data/runs|tinker_cookbook|nemo_rl|megatron/bridge|/app/training)[^\"]*)\", line (\\d+), in (\\w+)', s)
seen = []
for f in ours:
    if f not in seen and 'site-packages' not in f[0]:
        seen.append(f)
for f, n, fn in seen[-8:]:
    print(f'  {f}:{n} {fn}')
def bare(match):
    # one exception appears with and without Ray's prefix, and again inside a quoted or JSON echo
    return match.group(0)[len(match.group(1) or ''):].rstrip('\\x22\\x27})] ')
def frames(k):
    # the traceback block that ends at this exception: the indented lines right above it, among the lines of
    # its writer (one Ray worker, or the process itself; workers write at once and their lines interleave)
    who = found[k].group(1) or ''
    block = []
    for line in reversed(s[max(0, found[k].start() - 200000):found[k].start()].split('\\n')[:-1]):
        if not line.startswith(who) or (not who and line.startswith('(')):
            continue
        text = line[len(who):]
        # a wrapping exception whose name the pattern does not know puts its own line (Name: ... raised:)
        # between the frames and the exception it quotes
        if not block and (not text or re.match(r'[\\w.]+: ', text) and not re.match(exception, text)):
            continue
        if not text.startswith(' '):
            break
        block.append(line)
    # the file of a SyntaxError has no function name
    return re.findall(r'File \"([^\"]+)\", line (\\d+)(?:, in (\\S+))?', '\\n'.join(reversed(block)))[-5:]
copies = {}
for k, match in enumerate(found):
    copies.setdefault(bare(match), []).append(k)
kept = [copies[bare(found[0])]] + sorted(copies.values(), key=lambda ks: ks[-1])[-4:]
for ks in sorted(set(map(tuple, kept))):
    # an echo has no frames of its own: an exception takes those of its first copy that has any, of 20 tried
    for f, n, fn in next(filter(None, map(frames, ks[:20])), []):
        print(f'  raised: {f}:{n} {fn}'.rstrip())
    print('ERROR', found[ks[0]].group(0))
PYEOF"
}

# refuse_if_gpus_busy: refuse when any GPU on $POD holds memory (a probe or model is resident);
# FORCE=1 overrides. A test sharing GPUs with a run skews its memory readings or OOMs it.
refuse_if_gpus_busy() {
  local used
  [ "${FORCE:-0}" = 1 ] && return 0
  # an idle H100 with no process on it read 4 MiB (observed 2026-11-06); pod_rotate_server.sh drains to < 500 MiB
  used=$(EX "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1>=500' | wc -l") \
    || { echo "ERROR: could not read GPU memory on $POD" >&2; exit 1; }
  if [ "$used" != 0 ]; then
    echo "ERROR: $used GPU(s) on $POD hold memory; a run is resident (FORCE=1 to share them):" >&2
    EX "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | head -4" >&2
    exit 1
  fi
}

# pod_memory_request <limit>: the memory a k8s pod requests for a POD_MEMORY_LIMIT: 128Gi, or the whole limit when it
# is lower, since Kubernetes refuses a request above the limit. Takes what `numfmt --from=iec-i` reads (an IEC binary
# suffix such as Gi, or plain bytes); a decimal unit such as G is refused.
pod_memory_request() {
  local limit_bytes
  limit_bytes=$(numfmt --from=iec-i "$1" 2> /dev/null) \
    || { echo "ERROR: POD_MEMORY_LIMIT=$1 is not an IEC binary quantity (Ki, Mi, Gi, Ti) or a byte count" >&2; return 1; }
  if [ "$limit_bytes" -lt "$(numfmt --from=iec-i 128Gi)" ]; then echo "$1"; else echo 128Gi; fi
}

# Reads pod_state.sh's lines for one pod on stdin and prints how the pod's training/ tree stands against
# <local tree>: `same`, `stale`, or `unknown` when no tree line arrived (a dropped exec, a pod without the tree).
tree_verdict() {
  local tree
  tree=$(sed -n 's|.*training/ tree \([0-9a-f]\{12\}\) (local: .*|\1|p' | tail -1)
  if [ -z "$tree" ]; then echo unknown; elif [ "$tree" = "$1" ]; then echo same; else echo stale; fi
}

# the backend a pod was deployed with; empty for a pod whose env names none
BACKEND_JSONPATH='{.spec.containers[0].env[?(@.name=="TINKERCLOUD_BACKEND")].value}'
# a pod's GPU limit; empty for a pod without GPUs
GPUS_JSONPATH='{.spec.containers[0].resources.limits.nvidia\.com/gpu}'
# the host directory a pod mounts as its HF cache; empty for a pod without one
HF_CACHE_JSONPATH='{.spec.volumes[?(@.name=="hfcache")].hostPath.path}'

# recreate_hint <deploy script>: print the command that recreates pod $POD as it runs now: its node, GPUs, image,
# memory limit, /data PVC, HF cache and profile (the backend its env names). Without DATA_PVC_SIZE the new pod mounts an empty emptyDir at /data.
# HF_CACHE_HOSTPATH is printed for a pod without a cache too, empty: the site file's would give it one.
recreate_hint() {
  local node backend profile gpus image mem hf pvc
  # a failed read prints no command: an empty value would let the deploy's defaults fill it in unseen
  node=$(kx get pod "$POD" -o jsonpath='{.spec.nodeName}') && [ -n "$node" ] \
    && backend=$(kx get pod "$POD" -o jsonpath="$BACKEND_JSONPATH") \
    && gpus=$(kx get pod "$POD" -o jsonpath="$GPUS_JSONPATH") \
    && image=$(kx get pod "$POD" -o jsonpath='{.spec.containers[0].image}') \
    && mem=$(kx get pod "$POD" -o jsonpath='{.spec.containers[0].resources.limits.memory}') \
    && hf=$(kx get pod "$POD" -o jsonpath="$HF_CACHE_JSONPATH") \
    && pvc=$(kx get pod "$POD" -o jsonpath='{.spec.volumes[?(@.name=="data")].persistentVolumeClaim.claimName}') \
    && { [ -z "$pvc" ] || pvc=$(kx get pvc "$pvc" -o jsonpath='{.spec.resources.requests.storage}'); } \
    || { echo "  (could not read pod $POD's spec; recreate it by hand with its node, profile, GPUs, image and memory limit)"; return; }
  # a pod records its backend, not its profile, and BACKEND= can set one the profile does not default to
  # a backend without a profile of its name (fake) leaves the profile open too: <deploy script> lists the profiles
  if [ -n "$backend" ] && grep -q "^  $backend)\$" "$1" 2> /dev/null; then
    profile=$backend
    echo "  (--profile below is the pod's backend; if it was deployed with BACKEND=$backend, name its own profile and BACKEND)"
  else
    # as it stands the shell refuses the whole line, so a pasted command deletes nothing
    profile="<its profile>"
    echo "  (the pod's backend, '$backend', names no profile: put the pod's profile in the command)"
  fi
  echo "  recreate it: kubectl -n $NS delete pod $POD && POD=$POD NODE=$node GPUS=${gpus:-0} IMAGE=$image POD_MEMORY_LIMIT=$mem" \
       "${pvc:+DATA_PVC_SIZE=$pvc }HF_CACHE_HOSTPATH=$hf $1 --profile $profile"
  [ -n "$pvc" ] || echo "  (its /data is an emptyDir: the recreate loses it)"
  case $(EX "[ -e $API_KEY_POD_FILE ] && echo held || echo none" 2> /dev/null) in
    held) echo "  (it holds an operator API key: when the recreate loses $API_KEY_POD_FILE, add API_KEY_FILE=<file>)" ;;
    none) ;;
    *) echo "  (could not read whether it holds an operator API key in $API_KEY_POD_FILE; if it does, add API_KEY_FILE=<file>)" ;;
  esac
}
