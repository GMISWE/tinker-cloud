#!/usr/bin/env bash
# Does the network keep other pods off every port of a pod but the API port? The NetworkPolicy the deploy applies
# says so, but only a CNI that enforces it makes it true, and the vLLM servers check no key. The pod first tries a
# TCP handshake with each of its listening ports at its own address; another tinkercloud pod of the namespace, of
# another trust domain, then tries the ports that answered. Nothing is sent.
#
#   scripts/pod_ports_check.sh <pod>
#
# Exit 0: only the API port answers the other pod. 1: another port does, or the API port does not. 2: not checked,
# which says nothing about the ports; the line gives the reason.
set -uo pipefail
POD="${1:?usage: pod_ports_check.sh <pod>}"
# shellcheck source=scripts/lib/cluster.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/cluster.sh"   # NS, kx, require_tunnel, TRUST_DOMAIN_LABEL, API_PORT
require_tunnel
export KX_TIMEOUT="${KX_TIMEOUT:-60}"
not_checked() { echo "NOT CHECKED: $POD: $1"; exit 2; }

# python3 -c "$ANSWERING" <address> [port...]: tries a connection to the address on the ports named or, with none
# named, on the ports in state LISTEN (0A) where it runs, all at once, 3 s each. Prints `answering`, the ports that
# accept, `silent`, and the ports that neither accept nor refuse.
ANSWERING='
import concurrent.futures, os, socket, sys
def listening():
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        if os.path.exists(table):   # a kernel without IPv6 has one
            for line in open(table).readlines()[1:]:
                local, state = line.split()[1], line.split()[3]
                if state == "0A":
                    yield int(local.split(":")[1], 16)
def state(port):
    try:
        socket.create_connection((sys.argv[1], port), timeout=3).close()
    except ConnectionRefusedError:
        return "refusing"
    except OSError:   # dropped until the timeout, or unreachable
        return "silent"
    return "answering"
ports = [int(p) for p in sys.argv[2:]] or sorted(set(listening()))
with concurrent.futures.ThreadPoolExecutor(64) as pool:
    states = list(zip(ports, pool.map(state, ports)))
for word in ("answering", "silent"):
    print(word, *(p for p, s in states if s == word), end=" ")
'
# try_from <pod> [port...]: sets `answering` and `silent` to the ports of $POD that are so for <pod>. One exec, not
# kx's four; fails when it does or its answer is cut short.
try_from() {
  local answer
  answer=$(timeout 30 kubectl -n "$NS" exec "$1" -- python3 -c "$ANSWERING" "$ip" "${@:2}") \
    && [[ $answer == answering*silent* ]] || return 1
  read -r -a answering <<< "${answer%silent*}"; answering=("${answering[@]:1}")
  read -r -a silent <<< "${answer#*silent}"
}

ip=$(kx get pod "$POD" -o jsonpath='{.status.podIP}') && [ -n "$ip" ] || not_checked "its address could not be read"
try_from "$POD" || try_from "$POD" || not_checked "its own ports could not be read"
own=("${answering[@]}") stalled=("${silent[@]}")
[[ " ${own[*]} " == *" $API_PORT "* ]] || not_checked "its API port $API_PORT does not answer the pod itself"
[ ${#own[@]} -gt 1 ] || not_checked "no port but the API port answers the pod itself, so there is none to be kept closed"

# <name> <Ready> <deletionTimestamp, when it is being deleted>, a pod a line
others=$(kx get pods -l "$TRUST_DOMAIN_LABEL,$TRUST_DOMAIN_LABEL!=$POD" -o jsonpath='{range .items[*]}{.metadata.name} {.status.conditions[?(@.type=="Ready")].status} {.metadata.deletionTimestamp}{"\n"}{end}') \
  || not_checked "the pods of $NS could not be listed"
mapfile -t others < <(awk 'NF == 2 && $2 == "True" {print $1}' <<< "$others")
[ ${#others[@]} -gt 0 ] || not_checked "no ready pod of another trust domain in $NS to ask from"
from="" asked=() deadline=$((SECONDS + 90))      # a deploy waits for this script
for other in "${others[@]}" "${others[@]}"; do   # the first one whose exec works, each asked twice
  [ $SECONDS -lt $deadline ] || break
  asked+=("$other")
  try_from "$other" "${own[@]}" && { from=$other; break; }
done
[ -n "$from" ] || not_checked "no exec worked on $(printf '%s\n' "${asked[@]}" | sort -u | paste -sd " ")"

open=() api=""
for port in "${answering[@]}"; do
  if [ "$port" = "$API_PORT" ]; then api=1; else open+=("$port"); fi
done
if [ ${#open[@]} -gt 0 ]; then
  echo "EXPOSED: $POD answers $from on port(s) ${open[*]} beside the API port: the NetworkPolicy $POD-trust-domain is missing, or the cluster's network does not enforce it, or another policy admits them"
  exit 1
fi
[ -n "$api" ] || { echo "CLOSED: $POD does not answer $from on the API port $API_PORT"; exit 1; }
# a server that is stalled now may answer the next caller
[ ${#stalled[@]} -eq 0 ] || not_checked "port(s) ${stalled[*]} listen and do not answer the pod itself now"
echo "OK: $POD answers $from on the API port $API_PORT alone, and itself on ${#own[@]} ports"
