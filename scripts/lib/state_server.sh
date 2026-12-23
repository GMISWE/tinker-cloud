#!/usr/bin/env bash
# The state server (Valkey) of one deployment: the deploy scripts, the tests, CI and a developer all start it here.
#
#   state_server.sh install        put the server's programs in place; needs the network the first time only
#   state_server.sh start <dir>    start the server that keeps its data and its unix socket in <dir>, and print
#                                  its URL, the value of TINKERCLOUD_STATE_URL. One already serving <dir> stays,
#                                  unless it is another version than the installed one: that one is restarted
#   state_server.sh stop <dir>     stop it, its data written; no server there is not an error
#
# Linux runs Valkey's own build of VERSION, checked against SHA256, from ~/.cache/tinkercloud. A Mac runs
# Homebrew's valkey, whatever its version: Valkey publishes no Mac build. The server listens on the socket only,
# which its user alone may open. <dir> is on a local disk: a start cannot see the server of
# another machine that shares it. Two starts of one <dir> at the same time are not guarded against.
set -euo pipefail
VERSION=9.2.2
SHA256=b6c293fe97ca05fc189258ae5ebe8ff3efddfb68d4060305b2be024884ec7c73   # of the x86_64 build for glibc 2.35 and later
WAIT_S=20   # for a server to answer, and to stop
MAX_MEMORY=1gb   # a record of a run or a checkpoint takes less than 1 KiB
die() { echo "state_server: $*" >&2; exit 1; }

case "$(uname -sm)" in
  "Linux x86_64") bin=$HOME/.cache/tinkercloud/valkey-$VERSION/bin ;;
  "Darwin arm64") bin=/opt/homebrew/bin ;;
  *) die "no Valkey build is named for $(uname -sm)" ;;
esac

install_server() {
  [ ! -x "$bin/valkey-server" ] || return 0
  [ "$(uname -s)" = Linux ] || die "no $bin/valkey-server; install it: brew install valkey"
  local home tmp name=valkey-$VERSION-jammy-x86_64
  home=$(dirname "$bin")
  mkdir -p "$(dirname "$home")"
  tmp=$(mktemp -d "$home.XXXXXX")
  # shellcheck disable=SC2064  # $tmp is this call's
  trap "rm -rf '$tmp'" EXIT
  curl -sSfL --max-time 300 -o "$tmp/build.tgz" "https://download.valkey.io/releases/$name.tar.gz"
  echo "$SHA256  $tmp/build.tgz" | sha256sum -c --quiet - >&2 || die "$name.tar.gz is not the build SHA256 names"
  tar -C "$tmp" -xzf "$tmp/build.tgz"
  # another install may have finished meanwhile: a rename onto its directory fails, and its build is the same one
  mv -T "$tmp/$name" "$home" 2> /dev/null || [ -x "$bin/valkey-server" ] || die "could not put the build at $home"
}

# valkey-cli waits for an answer without end, and macOS has no `timeout`: perl's alarm ends it after 2 s.
# The server has no password: one in the caller's environment only adds a warning to the reply
ask() { env -u REDISCLI_AUTH -u VALKEYCLI_AUTH perl -e 'alarm 2; exec @ARGV' "$bin/valkey-cli" -s "$dir/valkey.sock" "$@" 2>&1; }
# the pid of the server of $dir, if one runs, and for a moment that of the child it has just forked. A server's title names its socket, as does its child's, which
# rewrites the append-only file under another program's name; the working directory tells it from
# one of another container's $dir, which a host's process list shows too (Linux only: a Mac runs no container of ours)
pids_of_server() {
  local processes pid
  processes=$(ps -axww -o pid=,command=) || die "cannot list the processes, so not tell whether a server of $dir runs"
  title="valkey-server unixsocket:$dir/valkey.sock" awk 'index($0, ENVIRON["title"]) { print $1 }' <<< "$processes" \
    | while read -r pid; do
        if [ -d /proc ] && ! [ "/proc/$pid/cwd" -ef "$dir" ]; then
          # another directory, or a process that has just ended (it has no command line then), or another user's
          readlink "/proc/$pid/cwd" > /dev/null || [ -z "$(tr -d '\0' 2> /dev/null < "/proc/$pid/cmdline")" ] \
            || die "process $pid may be the server of $dir, and this user cannot tell"
        else
          echo "$pid"
        fi
      done
}
# without a limit while the server says that it reads its data; with may_end, also until its process ends
wait_for_answer() {  # <what failed> [may_end]
  local end=$((SECONDS + WAIT_S)) reply
  until reply=$(ask PING); [ "$reply" = PONG ]; do
    case "$reply" in LOADING*) end=$((SECONDS + WAIT_S)) ;; esac
    if [ "${2:-}" = may_end ] && gone; then return 0; fi
    [ "$SECONDS" -lt "$end" ] || die "$1 after $WAIT_S s; its log: $dir/valkey.log"
    sleep 0.05
  done
}
gone() {
  local pids
  pids=$(pids_of_server) || exit 1   # by hand: `set -e` is off inside a condition
  [ -z "$pids" ]
}
stop_server() {
  local pid pids end=$((SECONDS + WAIT_S))
  pids=$(pids_of_server)
  for pid in $pids; do
    kill "$pid" || true   # TERM: it writes its data and exits. One that is gone by now is no error; the loop judges
  done
  until gone; do
    [ "$SECONDS" -lt "$end" ] || die "the server of $dir (pid $pids) still runs after $WAIT_S s; its log: $dir/valkey.log"
    sleep 0.05
  done
}

cmd=${1:-}
case "$cmd $#" in
  "install 1") install_server; exit 0 ;;
  "start 2"|"stop 2") ;;
  *) die "usage: $0 install | start <dir> | stop <dir>" ;;
esac
if [ "$cmd" = stop ] && [ ! -d "$2" ]; then exit 0; fi
umask 077   # the data is as private as the socket
mkdir -p "$2"
dir=$(cd "$2" && pwd -P)   # one spelling: pids_of_server compares it
# `ps` prints other characters as the locale has it, and a URL reads some of them as its own
[[ ! $dir =~ [^A-Za-z0-9/._-] ]] || die "$dir holds a character other than A-Z a-z 0-9 / . _ -"
# sun_path holds 104 bytes on macOS and 108 on Linux, the closing NUL included
[ "$(printf %s "$dir/valkey.sock" | wc -c)" -lt 104 ] || die "$dir is too long for a unix socket's path"
if [ "$cmd" = stop ]; then stop_server; exit 0; fi

install_server
if ! gone; then   # by its process, not its socket: a second server on the same files would ruin them
  wait_for_answer "the server of $dir (pid $(pids_of_server)) runs but does not answer" may_end
fi
if ! gone; then
  running=$(ask INFO server | tr -d '\r' | sed -n 's/^valkey_version://p') \
    || gone || die "the server of $dir does not tell its version"
  installed=$("$bin/valkey-server" --version | sed -E 's/.* v=([^ ]+).*/\1/')
  [ "$running" = "$installed" ] || stop_server
fi
if gone; then
  case "$(ask PING)" in
    "Could not connect"*) ;;
    *) die "a server that is no process of this machine or container serves $dir" ;;
  esac
  # noeviction: a full server refuses a write; an evicting one would drop records
  "$bin/valkey-server" --daemonize yes --port 0 --unixsocket "$dir/valkey.sock" --unixsocketperm 700 --dir "$dir" \
    --logfile "$dir/valkey.log" --appendonly yes --appendfsync everysec --save "" --maxmemory-policy noeviction \
    > /dev/null || die "the server did not start; its log: $dir/valkey.log"
  wait_for_answer "the server of $dir is not ready"
fi
# here, not at the server's start: one that runs already may be from a script that set no limit
reply=$(ask CONFIG SET maxmemory "$MAX_MEMORY") && [ "$reply" = OK ] || die "the server of $dir takes no memory limit: $reply"
echo "redis+unix://$dir/valkey.sock"
