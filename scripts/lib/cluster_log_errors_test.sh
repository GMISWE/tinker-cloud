#!/usr/bin/env bash
# Cases for pod_log_errors of scripts/lib/cluster.sh. EX runs its command in a local shell, so no pod is
# needed. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/cluster_log_errors_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
EX() { bash -c "$1"; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
case_is() {  # <name> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
# errors_of <log name>: its exception lines, joined by "|"
errors_of() { pod_log_errors "$T/$1.log" | grep '^ERROR ' | sed 's/^ERROR //' | paste -sd'|'; }
# raised_of <log name> <text of an exception line>: the "raised:" frames printed above that exception, on one line
raised_of() {
  pod_log_errors "$T/$1.log" | awk -v want="$2" '
    /^  raised: / { sub(/^  raised: /, ""); frames = frames (frames == "" ? "" : " | ") $0; next }
    /^ERROR / { if (index($0, want)) print frames; frames = "" }'
}

# An exception raised inside a library, below six library frames and one frame of ours. Without the
# "raised:" lines the output names only the caller in /app/training, never the line that raised.
{
  echo 'INFO starting'
  echo '(Worker pid=7) Traceback (most recent call last):'
  echo '(Worker pid=7)   File "/app/training/backends/x/backend.py", line 10, in create_model'
  for i in 1 2 3 4 5 6; do echo "(Worker pid=7)   File \"/opt/lib/site-packages/lib/outer$i.py\", line $i, in outer$i"; done
  echo '(Worker pid=7)   File "/opt/lib/core/layer.py", line 445, in <lambda>'
  echo '(Worker pid=7) AssertionError: the layer refuses this mode'
  echo 'ERROR create_model failed'
} > "$T/library.log"
out=$(pod_log_errors "$T/library.log")
case_is "our frame is kept" 1 "$(grep -c '^  /app/training/backends/x/backend.py:10 create_model$' <<< "$out")"
case_is "the line that raised is printed, a <lambda> too" 1 "$(grep -c '^  raised: /opt/lib/core/layer.py:445 <lambda>$' <<< "$out")"
case_is "five frames lead to the exception" 5 "$(grep -c '^  raised: ' <<< "$out")"
case_is "the exception line is last" "ERROR (Worker pid=7) AssertionError: the layer refuses this mode" "$(tail -n 1 <<< "$out")"

# A caught exception at start-up, a worker's root error, the server's error about the failed model, then
# a shutdown exception without a message. Printing the last exception alone names the shutdown; printing
# the first and the last names neither the root nor its consequence.
{
  echo 'Traceback (most recent call last):'
  echo '  File "/opt/lib/optional.py", line 2, in load'
  echo "ModuleNotFoundError: No module named 'extra'"
  echo '(Worker pid=7) Traceback (most recent call last):'
  echo '(Worker pid=7)   File "/opt/lib/core/compile.py", line 77, in trace'
  echo "(Worker pid=7) AttributeError: 'NoneType' object has no attribute 'x'"
  echo 'Traceback (most recent call last):'
  echo '  File "/app/training/backends/x/backend.py", line 20, in train'
  echo 'RuntimeError: model m failed before this step ran'
  echo 'asyncio.exceptions.CancelledError'
} > "$T/chain.log"
case_is "every different exception is named, in order" \
  "ModuleNotFoundError: No module named 'extra'|(Worker pid=7) AttributeError: 'NoneType' object has no attribute 'x'|RuntimeError: model m failed before this step ran|asyncio.exceptions.CancelledError" \
  "$(errors_of chain)"
case_is "the root has its raising line" "/opt/lib/core/compile.py:77 trace" "$(raised_of chain AttributeError)"
# the consequence's own traceback has one frame: it must not borrow the worker's
case_is "the consequence has its own frame only" "/app/training/backends/x/backend.py:20 train" "$(raised_of chain 'RuntimeError: model m')"
case_is "a line without frames prints none" "" "$(raised_of chain CancelledError)"

# More than five different exceptions: the first, which the others may follow from, and the last four are
# printed, so the output stays short and a root is not lost behind its consequences.
for i in 1 2 3 4 5 6; do echo "ValueError: number $i"; done > "$T/many.log"
case_is "the first and the last four different exceptions" "ValueError: number 1|ValueError: number 3|ValueError: number 4|ValueError: number 5|ValueError: number 6" "$(errors_of many)"

# An exception caught at start-up comes again as the last line, after four others. The last line of the log is
# always named; a cut by first appearance drops it.
{ echo 'ConnectionError: refused'; for i in 1 2 3 4; do echo "ValueError: number $i"; done; echo 'ConnectionError: refused'; } > "$T/again.log"
case_is "the exception of the last line is kept" "ConnectionError: refused|ValueError: number 2|ValueError: number 3|ValueError: number 4" "$(errors_of again)"

# A class named Exception alone is an exception line: no output would read as "no error".
echo '(W pid=1) Exception: boom' > "$T/plain.log"
case_is "a plain Exception is seen" "(W pid=1) Exception: boom" "$(errors_of plain)"

# One exception logged four times: as a bare line, by a worker with its traceback, with Ray's repeat count
# and its note on the first repeat, and inside a JSON string. It is one exception, and its frames are those of the first copy that has any.
{
  echo 'TypeError: forward() takes 2 arguments'
  echo '(Worker pid=7)   File "/opt/lib/core/a.py", line 1, in f'
  echo '(Worker pid=7) TypeError: forward() takes 2 arguments'
  echo '(Worker pid=8) TypeError: forward() takes 2 arguments [repeated 2x across cluster] (Ray deduplicates logs by default. Set RAY_DEDUP_LOGS=0 to disable)'
  echo '{"detail": "x'
  echo 'TypeError: forward() takes 2 arguments"}'
} > "$T/echo.log"
case_is "copies of one exception are one" "TypeError: forward() takes 2 arguments" "$(errors_of echo)"
case_is "with the frames of the copy that has them" "/opt/lib/core/a.py:1 f" "$(raised_of echo TypeError)"

# Messages that end alike, or begin alike for 130 characters, are different exceptions.
long=$(printf 'x%.0s' $(seq 130))
{
  echo '(Worker pid=7) TypeError: forward() takes 2 arguments'
  echo 'RuntimeError: step() takes 2 arguments'
  echo "KeyError: $long for layer A"
  echo "KeyError: $long for layer B"
} > "$T/alike.log"
case_is "messages alike in part are different exceptions" 4 "$(pod_log_errors "$T/alike.log" | grep -c '^ERROR ')"

# An exception line without a message, here with Ray's repeat count, then a consequence without a traceback.
# A pattern that needs a message misses the assertion, and the consequence takes its frame.
{
  echo '(Worker pid=7)   File "/opt/lib/core/layer.py", line 445, in fwd'
  echo '(Worker pid=7) AssertionError [repeated 2x across cluster]'
  echo 'RuntimeError: model m failed before this step ran'
} > "$T/bare.log"
case_is "an exception without a message is one" 2 "$(pod_log_errors "$T/bare.log" | grep -c '^ERROR ')"
case_is "and keeps its frame" "/opt/lib/core/layer.py:445 fwd" "$(raised_of bare AssertionError)"
case_is "which the consequence does not take" "" "$(raised_of bare RuntimeError)"

# Ray's header line names the task error before the worker's frames. Matching it as an exception gives the
# driver's frames to it and takes the worker's frames from the exception that ends them.
{
  echo '  File "/opt/ray/worker.py", line 9, in get'
  echo 'ray.exceptions.RayTaskError(OutOfMemoryError): ray::Worker.train() (pid=5)'
  echo '  File "/opt/lib/core/alloc.py", line 4, in grow'
  echo 'torch.OutOfMemoryError: CUDA out of memory'
} > "$T/ray.log"
case_is "Ray's header is no exception" "torch.OutOfMemoryError: CUDA out of memory" "$(errors_of ray)"
case_is "the worker's frame is the raising line" "/opt/lib/core/alloc.py:4 grow" "$(raised_of ray OutOfMemoryError)"

# Two workers fail at once and their lines interleave; worker 2's exception and 30 KB of its lines lie between
# worker 1's frames and worker 1's exception. Each exception takes all of its own worker's frames and none of
# the other's; a window cut by size before the lines are sorted by writer loses worker 1's first frame.
{
  echo '(W pid=1)   File "/opt/a.py", line 1, in f'
  for i in $(seq 600); do echo "(W pid=2) a line of fifty characters or so, number $i ....."; done
  echo '(W pid=2)   File "/opt/z.py", line 9, in other'
  echo '(W pid=2)   File "/opt/z.py", line 10, in more'
  echo '(W pid=2) OSError: two'
  echo '(W pid=1)   File "/opt/a.py", line 2, in g'
  echo '(W pid=1) ValueError: one'
} > "$T/workers.log"
case_is "the first worker's frames" "/opt/a.py:1 f | /opt/a.py:2 g" "$(raised_of workers 'ValueError: one')"
case_is "the second worker's frames" "/opt/z.py:9 other | /opt/z.py:10 more" "$(raised_of workers 'OSError: two')"

# A worker's exception that the pattern does not match (a digit ends its class name), then the server's own
# error: the server's exception takes no frame of the worker's lines.
{
  echo '(W pid=1)   File "/opt/a.py", line 1, in f'
  echo '(W pid=1) lib.Http2: gone'
  echo 'RuntimeError: model failed'
} > "$T/unmatched.log"
case_is "a worker's frames stay with the worker" "" "$(raised_of unmatched RuntimeError)"

# A traceback whose last line the pattern does not match, a log line, then an exception of the same writer
# without a traceback: the old traceback's frames are not its frames.
{
  echo '  File "/opt/lib/http.py", line 3, in get'
  echo 'httpx.ReadTimeout: timed out'
  echo 'INFO retry ok'
  echo 'RuntimeError: model m failed'
} > "$T/stale.log"
case_is "frames come from the block right above" "" "$(raised_of stale RuntimeError)"

# A wrapping exception's line and an empty line stand between the frames and the exception it quotes: the
# frames are still that exception's. Stopping at any unindented line loses the raising line of a wrapped error.
{
  echo '  File "/opt/lib/fx.py", line 8, in call'
  echo "lib.exc.CompilerFailed: backend='x' raised:"
  echo ''
  echo "AttributeError: 'NoneType' object has no attribute 'y'"
} > "$T/wrapped.log"
case_is "a wrapped exception keeps its frames" "/opt/lib/fx.py:8 call" "$(raised_of wrapped AttributeError)"

# A long message, alone and with Ray's repeat count: the count falls behind the 300 characters kept of a
# message, where it cannot be told from the message.
{ echo "(W pid=1) ValueError: $long$long$long"; echo "(W pid=2) ValueError: $long$long$long [repeated 3x across cluster]"; } > "$T/longrepeat.log"
case_is "a long repeated exception is one" 1 "$(pod_log_errors "$T/longrepeat.log" | grep -c '^ERROR ')"

# The file that holds a syntax error is printed without a function name; skipping it blames the importer.
{
  echo '  File "/app/x.py", line 1, in <module>'
  echo '  File "/app/y.py", line 7'
  echo '    def f(:'
  echo 'SyntaxError: invalid syntax'
} > "$T/syntax.log"
case_is "a frame without a function" "/app/x.py:1 <module> | /app/y.py:7" "$(raised_of syntax SyntaxError)"

# A log without an exception prints nothing: a caller reads empty output as "no error".
echo 'INFO all good' > "$T/clean.log"
case_is "no exception, no output" "" "$(pod_log_errors "$T/clean.log")"

exit "$fails"
