#!/usr/bin/env bash
# Cases for SERVER_HEALTH of scripts/lib/cluster.sh against a local stand-in for the server's /health. EX runs
# its command in a local shell, so no pod is needed. One line per case, `ok <case>` or `not ok <case>`; exit 1
# if any case is not ok.
#
#   scripts/lib/server_health_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
EX() { bash -c "$1"; }
T=$(mktemp -d)
fails=0

# the stand-in answers /health with the status and body in $T/status and $T/body, read per request
cat > "$T/standin.py" <<'PY'
import http.server, pathlib, sys
d = pathlib.Path(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = (d / "body").read_bytes()
        self.send_response(int((d / "status").read_text()))
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
(d / "port").write_text(str(s.server_address[1]))
s.serve_forever()
PY
echo 200 > "$T/status"; echo '{}' > "$T/body"
python3 "$T/standin.py" "$T" & standin=$!
trap 'kill $standin 2>/dev/null; rm -rf "$T"' EXIT
for _ in $(seq 1 50); do [ -s "$T/port" ] && break; sleep 0.1; done
[ -s "$T/port" ] || { echo "not ok stand-in did not start"; exit 1; }
health=${SERVER_HEALTH//localhost:$API_PORT/127.0.0.1:$(cat "$T/port")}

case_is() {  # <case> <status> <body> <want>
  echo "$2" > "$T/status"; printf '%s' "$3" > "$T/body"
  got=$(EX "$health")
  if [ "$got" = "$4" ]; then echo "ok $1"; else echo "not ok $1: want '$4', got '$got'"; fails=1; fi
}

# the gateway with no engine registered answers 200: not ready (a readiness on the status alone passed here)
case_is "no engine" 200 '{"status":"healthy","engines":[]}' "engines:"
# one engine DOWN beside one UP: not ready
case_is "one engine down" 200 '{"engines":[{"name":"a","state":"UP"},{"name":"b","state":"DOWN"}]}' "engines:a=UP,b=DOWN"
# an UP engine whose own /health did not answer: not ready
case_is "one engine up with an error" 200 '{"engines":[{"name":"a","state":"UP"},{"name":"b","state":"UP","error":"x"}]}' "engines:a=UP,b=UP(error)"
# every engine UP: ready
case_is "all up" 200 '{"engines":[{"name":"a","state":"UP"},{"name":"b","state":"UP"}]}' 200
# a status other than 200 is printed as it is
case_is "server error" 503 '{"error":"x"}' 503
# nothing answers: curl's 000
kill $standin; wait $standin 2>/dev/null
got=$(EX "$health")
if [ "$got" = 000 ]; then echo "ok nothing answers"; else echo "not ok nothing answers: want '000', got '$got'"; fails=1; fi
exit $fails
