#!/usr/bin/env bash
# Cases for scripts/lib/state_server.sh with a real Valkey, in a directory of the test's own. One line per case,
# `ok <case>` or `not ok <case>`; exit 1 if any case is not ok. The first run downloads the server.
#
#   scripts/lib/state_server_test.sh
set -uo pipefail
script=$(cd "$(dirname "$0")" && pwd)/state_server.sh
T=$(mktemp -d /tmp/tcstate.XXXXXX)   # a unix socket's path is short
T=$(cd "$T" && pwd -P)   # macOS: /tmp is a link
d=$T/state
trap '"$script" stop "$d"; rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
"$script" install || { echo "not ok install"; exit 1; }
cli=$HOME/.cache/tinkercloud/$(sed -n 's/^VERSION=/valkey-/p' "$script")/bin/valkey-cli
[ "$(uname -s)" = Linux ] || cli=/opt/homebrew/bin/valkey-cli
ask() { "$cli" -s "$d/valkey.sock" "$@" 2>&1 | tr -d '\r'; }
pid() { ask INFO server | sed -n 's/^process_id://p'; }

case_is "start prints the URL alone" "redis+unix://$d/valkey.sock" "$("$script" start "$d")"
first=$(pid)
# catches: a second start (every rotate runs one) that starts another server over the same files
"$script" start "$d" > /dev/null
case_is "a second start keeps the running server" "$first" "$(pid)"
# catches: a password for another server in the caller's environment taken for this one's failure
case_is "a password in the environment changes nothing" "redis+unix://$d/valkey.sock" \
  "$(REDISCLI_AUTH=x VALKEYCLI_AUTH=x "$script" start "$d" 2>&1)"
# catches: a second server over the same files, reached by another spelling of their directory
ln -s "$d" "$T/link"
case_is "a start through a symlink finds the same server" "redis+unix://$d/valkey.sock $first" "$("$script" start "$T/link") $(pid)"
# catches: a server that evicts records when it is full, or listens beyond its socket
ask SET old v > /dev/null; ask CONFIG SET maxmemory 1 > /dev/null
case_is "a full server refuses a write and drops nothing" "OOM v" "$(ask SET new v | cut -c1-3) $(ask GET old)"
# catches: a server started without a limit (by an earlier script) left without one, which takes the target's memory
ask CONFIG SET maxmemory 0 > /dev/null; "$script" start "$d" > /dev/null
case_is "a start gives the server its memory limit, a running one too" "1073741824 noeviction" \
  "$(ask CONFIG GET maxmemory | tail -1) $(ask CONFIG GET maxmemory-policy | tail -1)"
case_is "it listens on no port" 0 "$(ask CONFIG GET port | tail -1)"
case_is "only its user opens the socket" srwx------ "$(find "$d/valkey.sock" -printf '%M' 2> /dev/null || stat -f %Sp "$d/valkey.sock")"
# catches: data another user of the host can read, where /data is a host or cluster directory
case_is "only its user reads the data" 0 "$(find "$d" -mindepth 1 -perm -040 -o -mindepth 1 -perm -004 | wc -l | tr -d ' ')"

ask SET kept v > /dev/null
# catches: a stop that takes the child that rewrites the append-only file for a second server, and signals neither
ask CONFIG SET rdb-key-save-delay 100000 > /dev/null; for i in $(seq 1 50); do ask SET "slow$i" v > /dev/null; done
ask BGREWRITEAOF > /dev/null
for _ in $(seq 1 50); do pgrep -f "valkey-aof-rewrite unixsocket:$d/" > /dev/null && break; sleep 0.1; done
case_is "a rewrite of the append-only file runs" yes "$(pgrep -f "valkey-aof-rewrite unixsocket:$d/" > /dev/null && echo yes)"
"$script" stop "$d"
case_is "  and stop ends the server" "Could not connect" "$(ask PING | cut -c1-17)"
"$script" stop "$d"; case_is "a stop with no server is no error" 0 $?
"$script" start "$d" > /dev/null
case_is "a start after a stop has the data" v "$(ask GET kept)"
# catches: data that lives only in memory. A pod's end is a kill, with no shutdown to write anything
ask SET killed v > /dev/null; sleep 1.5   # appendfsync everysec
kill -9 "$(pid)"
"$script" start "$d" > /dev/null
case_is "a start after a kill has the data, over the stale socket" v "$(ask GET killed)"

# catches: a server taken for gone because its socket is: a second one over the same files splits the state
running=$(pid); rm "$d/valkey.sock"
sed 's/^WAIT_S=20 /WAIT_S=1 /' "$script" > "$T/short_wait.sh"
case_is "a server that lost its socket gets no second one" "1 1" \
  "$(bash "$T/short_wait.sh" start "$d" 2>&1 | grep -c "pid $running) runs but does not answer") $(pgrep -f "valkey-server unixsocket:$d/" | wc -l | tr -d ' ')"
"$script" stop "$d"; case_is "  and stop still ends it" gone "$(kill -0 "$running" 2> /dev/null || echo gone)"
"$script" start "$d" > /dev/null

# catches: a start that waits without end on a server that takes connections and answers nothing
running=$(pid); kill -STOP "$running"; before=$SECONDS
bash "$T/short_wait.sh" start "$d" > /dev/null 2>&1; rc=$?
case_is "a stuck server fails the start in time" "1 in time" "$rc $([ $((SECONDS - before)) -lt 10 ] && echo in time)"
kill -CONT "$running"

# catches: a server that reads a lot of data given up on; it says LOADING for 3 s here, past the wait of 1 s
{ sed '/^case "$cmd $#" in/,$d' "$T/short_wait.sh"
  echo "dir=$T; t0=\$SECONDS; ask() { if [ \$((SECONDS - t0)) -lt 3 ]; then echo 'LOADING x'; else echo PONG; fi; }"
  echo 'wait_for_answer "gave up"; echo waited'; } > "$T/loading.sh"
case_is "a server that reads its data is waited for" waited "$(bash "$T/loading.sh" start "$d" 2>&1)"

# catches: a start that waits for a server that is ending, then fails with none running
running=$(pid); kill -STOP "$running"
"$script" start "$d" > "$T/late_start" 2>&1 & late=$!
sleep 1; kill -KILL "$running"; wait "$late"; rc=$?
case_is "a start while the server ends brings up the next" "0 new" "$rc $([ "$(pid)" != "$running" ] && [ -n "$(pid)" ] && echo new)"

# catches: a stop that needs the network where the build is not installed
mkdir "$T/home"
case_is "a stop installs nothing" "0 0" "$(HOME=$T/home "$script" stop "$T/never" > /dev/null 2>&1; echo $?) $(find "$T/home" -mindepth 1 | wc -l | tr -d ' ')"

# catches: an upgrade that never takes effect, since a deploy leaves the server running
sed 's/^  installed=.*/  installed=0.0.0/' "$script" > "$T/other_version.sh"
before=$(pid)
bash "$T/other_version.sh" start "$d" > /dev/null
case_is "a start with another version installed restarts it" "restarted v" "$([ "$(pid)" != "$before" ] && echo restarted) $(ask GET kept)"

# catches: a second server over the same files where the processes cannot be listed
mkdir "$T/no_ps"; printf '#!/bin/sh\nexit 1\n' > "$T/no_ps/ps"; chmod +x "$T/no_ps/ps"
before=$(pid)
case_is "a start that cannot list the processes is refused" "1 $before" \
  "$(PATH=$T/no_ps:$PATH "$script" start "$d" 2>&1 | grep -c 'cannot list the processes') $(pid)"

# catches: a second server over the files of one that runs in another container, whose processes `ps` does not list
printf '#!/bin/sh\n' > "$T/no_ps/ps"
case_is "a start beside a server of another container is refused" "1 $before" \
  "$(PATH=$T/no_ps:$PATH "$script" start "$d" 2>&1 | grep -c 'no process of this machine or container') $(pid)"

# catches: another user's server taken for gone. Process 1 stands in for it: only root may read its directory
if [ -d /proc ] && ! readlink /proc/1/cwd > /dev/null; then
  printf '#!/bin/sh\necho "1 valkey-server unixsocket:%s/valkey.sock"\n' "$d" > "$T/no_ps/ps"
  case_is "another user's server is neither started again nor called stopped" "1 1" \
    "$(PATH=$T/no_ps:$PATH "$script" start "$d" 2>&1 | grep -c 'cannot tell') $(PATH=$T/no_ps:$PATH "$script" stop "$d" 2>&1 | grep -c 'cannot tell')"
fi

# catches: a server no later call finds (`ps` in another locale), or whose URL names another socket (#, ?, %)
case_is "a directory with a character a URL or ps changes is refused" "1 1" \
  "$("$script" start "$T/é" 2>&1 | grep -c 'holds a character') $("$script" start "$T/run#1" 2>&1 | grep -c 'holds a character')"

long=$T/$(printf 'x%.0s' $(seq 1 100))
case_is "a directory too long for a socket is refused" 1 "$("$script" start "$long" 2>&1 | grep -c 'too long for a unix socket')"
exit $fails
