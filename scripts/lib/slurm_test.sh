#!/usr/bin/env bash
# shellcheck disable=SC2319  # each `$(<condition>; echo $?)` hands expect() the condition's own status
# shellcheck disable=SC2034  # the deploy's settings (POD, GPUS, SLURM_*) are set here for slurm.sh to read
# Cases for scripts/lib/slurm.sh without a cluster: SL is a stub that answers by the login-node script it is
# given, and the batch script runs locally with stub enroot and srun. One line per case, `ok <case>` or
# `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/slurm_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# no case reaches a cluster; cluster.sh refuses to load without these
export KUBECONFIG=/nonexistent NS=ns DEFAULT_NODE=node
# shellcheck source=scripts/lib/cluster.sh
. "$here/cluster.sh"
# shellcheck source=scripts/lib/slurm.sh
. "$here/slurm.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "ok $1"; }
not_ok() { echo "not ok $1: $2"; fails=1; }
expect() {  # <case> <condition result 0|1> <evidence>
  if [ "$2" = 0 ]; then ok "$1"; else not_ok "$1" "$3"; fi
}
sleep() { :; }   # the deploy's polls run at once

# a cluster file: the required keys, plus the KEY=VALUE lines given
cluster_file() {
  local f=$T/cluster-$RANDOM.yaml kv
  printf 'login: ssh login1\ndata_dir: %s/data\nsquash_dir: %s/images\ntime_limit: "7-00:00:00"\n' "$T" "$T" > "$f"
  for kv in "$@"; do printf '%s: %s\n' "${kv%%=*}" "${kv#*=}" >> "$f"; done
  printf '%s' "$f"
}
# load <file>: slurm_cluster_load in a subshell; prints its output and the variables it set
load() {
  ( slurm_cluster_load "$1" && for v in SLURM_LOGIN SLURM_DATA_DIR SLURM_SQUASH_DIR SLURM_TIME_LIMIT SLURM_PARTITION \
      SLURM_ACCOUNT SLURM_HF_CACHE_DIR SLURM_REGISTRY_CREDENTIALS; do echo "$v=${!v}"; done ) 2>&1
}

# --- the cluster file ---------------------------------------------------------------------------------------
# catches: a key the loader drops or renames, or an optional key that gets a value it was not given
out=$(load "$(cluster_file partition=gpu account=lab hf_cache_dir=/hf)"); rc=$?
out2=$(load "$(cluster_file)")
expect cluster-valid "$([ $rc = 0 ] && grep -qx 'SLURM_LOGIN=ssh login1' <<< "$out" && grep -qx 'SLURM_TIME_LIMIT=7-00:00:00' <<< "$out" \
  && grep -qx 'SLURM_PARTITION=gpu' <<< "$out" && grep -qx 'SLURM_ACCOUNT=lab' <<< "$out" && grep -qx 'SLURM_HF_CACHE_DIR=/hf' <<< "$out" \
  && grep -qx 'SLURM_PARTITION=' <<< "$out2" && grep -qx 'SLURM_ACCOUNT=' <<< "$out2"; echo $?)" "$out"

# catches: a misspelt key (`acount`) that the loader ignores, leaving the job on the default account
out=$(load "$(cluster_file acount=lab)"); rc=$?
expect cluster-unknown-key "$([ $rc != 0 ] && [[ "$out" == *acount* ]]; echo $?)" "rc=$rc $out"

# catches: a required key that the loader lets through empty, which then reaches sbatch or a mount
for key in login data_dir squash_dir time_limit; do
  f=$(cluster_file); grep -v "^$key:" "$f" > "$f.cut"
  out=$(load "$f.cut"); rc=$?
  expect "cluster-missing-required: $key" "$([ $rc != 0 ] && [[ "$out" == *"needs $key"* ]]; echo $?)" "rc=$rc $out"
done

# catches: a required key given as "", which put the job's output, /data and its mkdir at the filesystem root
f=$(cluster_file); grep -v '^data_dir:' "$f" > "$f.cut"; echo 'data_dir: ""' >> "$f.cut"
out=$(load "$f.cut"); rc=$?
expect cluster-empty-required "$([ $rc != 0 ] && [[ "$out" == *"needs data_dir"* ]]; echo $?)" "rc=$rc $out"

# catches: a directory with a comma or a space, which split the job's --container-mounts list and its mkdir
out=$(load "$(cluster_file 'hf_cache_dir=/srv/hf,cache')"); rc=$?
expect cluster-path-separator "$([ $rc != 0 ] && [[ "$out" == *"hf_cache_dir holds a space, a comma or a colon"* ]]; echo $?)" "rc=$rc $out"

# catches: a multi-line value, which would add lines to the batch script's directives
f=$(cluster_file); printf 'account: |\n  lab\n  #SBATCH --nodes=8\n' >> "$f"
out=$(load "$f"); rc=$?
expect cluster-multiline-value "$([ $rc != 0 ] && [[ "$out" == *"account is not one line"* ]]; echo $?)" "rc=$rc $out"

# catches: an unquoted `1:00:00`, which YAML reads as the integer 3600 and sbatch as 3600 minutes
f=$(cluster_file); grep -v '^time_limit:' "$f" > "$f.cut"; echo 'time_limit: 1:00:00' >> "$f.cut"
out=$(load "$f.cut"); rc=$?
expect cluster-non-string-value "$([ $rc != 0 ] && [[ "$out" == *"time_limit is 3600, not a string"* ]]; echo $?)" "rc=$rc $out"

# catches: a file that parses to a list or a string, which the loader would read as no settings
printf -- '- login\n' > "$T/list.yaml"
out=$(load "$T/list.yaml"); rc=$?
expect cluster-not-a-mapping "$([ $rc != 0 ] && [[ "$out" == *"not a mapping"* ]]; echo $?)" "rc=$rc $out"

# catches: a missing or unreadable file, which ended the deploy in a Python traceback
out=$(load "$T/absent.yaml"); rc=$?
expect cluster-file-unreadable "$([ $rc != 0 ] && [[ "$out" == "ERROR: cannot read the cluster file: "*"absent.yaml"* ]] && [[ "$out" != *Traceback* ]]; echo $?)" "rc=$rc $out"

# catches: a file that is not YAML, which ended the deploy in a Python traceback
printf '"login: ssh\n' > "$T/bad.yaml"
out=$(load "$T/bad.yaml"); rc=$?
rc_bad=$rc; out_bad=$out
# ... or nests deeper than Python's recursion limit, which PyYAML's composer raises as RecursionError; and the
# duplicate check looping on a mapping that merges itself
python3 -c "print('login: ' + '[' * 1000 + ']' * 1000)" > "$T/deep.yaml"; printf '&a {login: s, <<: *a}\n' > "$T/cycle.yaml"
out=$(load "$T/deep.yaml"); rc=$?
expect cluster-not-yaml "$([ $rc_bad != 0 ] && [[ "$out_bad" == "ERROR: $T/bad.yaml is not YAML"* ]] && [[ "$out_bad" != *Traceback* ]] \
  && [ $rc != 0 ] && [[ "$out" == "ERROR: $T/deep.yaml nests too deep"* ]] && [[ "$out" != *Traceback* ]] \
  && [[ "$(load "$T/cycle.yaml")" == "ERROR: $T/cycle.yaml needs data_dir"* ]]; echo $?)" \
  "bad: rc=$rc_bad ${out_bad:0:100}; deep: rc=$rc ${out:0:100}"

# catches: a key given twice, of which YAML keeps the last without a word
f=$(cluster_file "login=ssh login2"); out=$(load "$f"); rc=$?
rc_own=$rc; out_own=$out
# ... in a mapping the file merges, which YAML flattens without a word
f=$(cluster_file); printf '<<: {partition: gpu, partition: cpu}\n' >> "$f"; out_merged=$(load "$f"); rc_merged=$?
# and not two keys that differ as written but compare equal in Python (1 == True), which are unknown keys instead
f=$(cluster_file '1=a' 'true=b'); out_equal=$(load "$f")
# and not an override in an anchored mapping that another merges, which construction flattens before reading it
f=$(cluster_file); printf 'x: &b {<<: {partition: gpu}, partition: cpu}\n<<: *b\n' >> "$f"; out_anchor=$(load "$f")
expect cluster-duplicate-key "$([ $rc_own != 0 ] && [[ "$out_own" == *"keys given twice ['login'] (lines [1, 5])"* ]] && [ $rc_merged != 0 ] \
  && [[ "$out_merged" == *"keys given twice ['partition']"* ]] && [[ "$out_equal" == *"unknown keys"* ]] \
  && [[ "$out_anchor" == *"unknown keys ['x']"* ]]; echo $?)" \
  "own: rc=$rc_own $out_own; merged: rc=$rc_merged $out_merged; 1/true: $out_equal; anchored: $out_anchor"

# catches: the duplicate check refusing a merge key, or counting a merged key the file then overrides
f=$(cluster_file 'partition=cpu'); printf '<<: {partition: gpu, account: a1}\n' >> "$f"
out=$(load "$f"); rc=$?
expect cluster-merge-key "$([ $rc = 0 ] && grep -qx SLURM_PARTITION=cpu <<< "$out" && grep -qx SLURM_ACCOUNT=a1 <<< "$out"; echo $?)" "rc=$rc $out"

# catches: a byte that is not UTF-8, which ended the deploy in a Python traceback (UnicodeDecodeError)
printf 'login: ssh \xff\n' > "$T/bytes.yaml"
out=$(load "$T/bytes.yaml"); rc=$?
expect cluster-bad-bytes "$([ $rc != 0 ] && [[ "$out" == "ERROR: $T/bytes.yaml is not YAML"* ]] && [[ "$out" != *Traceback* ]]; echo $?)" "rc=$rc ${out:0:120}"

# --- the batch script ----------------------------------------------------------------------------------------
POD=tc-test GPUS=4 IMAGE=registry.example.com/team/image:tag
TARGET_ENV=(PYTHONUNBUFFERED=1 "TINKERCLOUD_BACKEND=automodel")
SLURM_DATA_DIR=$T/data SLURM_SQUASH_DIR=$T/images SLURM_TIME_LIMIT=2-00:00:00 SLURM_HF_CACHE_DIR=""
SLURM_PARTITION="" SLURM_ACCOUNT="" SLURM_REGISTRY_CREDENTIALS=""
batch=$(slurm_batch)
# catches: a job that shares its node (no --exclusive) or is sized per GPU, a time limit or GPU count dropped
expect batch-directives "$(grep -q '^#SBATCH --nodes=1 --ntasks=1 --exclusive --mem=0$' <<< "$batch" \
  && grep -qx '#SBATCH --time=2-00:00:00' <<< "$batch" && grep -qx '#SBATCH --gres=gpu:4' <<< "$batch"; echo $?)" "$(grep SBATCH <<< "$batch")"
batch_set=$(SLURM_PARTITION=gpu SLURM_ACCOUNT=lab slurm_batch)
# catches: an empty `--partition=` or `--account=` directive when the cluster file sets none
expect batch-optional-directives "$(! grep -q -e '--partition' -e '--account' <<< "$batch" \
  && grep -qx '#SBATCH --partition=gpu' <<< "$batch_set" && grep -qx '#SBATCH --account=lab' <<< "$batch_set"; echo $?)" "$(grep SBATCH <<< "$batch_set")"

# catches: a registry host left as `host/path`, which enroot reads as a Docker Hub repository
expect enroot-ref "$([ "$(slurm_enroot_ref registry.example.com/team/image:tag)" = 'registry.example.com#team/image:tag' ] \
  && [ "$(slurm_enroot_ref localhost/image)" = 'localhost#image' ] && [ "$(slurm_enroot_ref team/image:tag)" = team/image:tag ] \
  && [ "$(slurm_enroot_ref nvcr.io#nvidia/pytorch:24.01)" = 'nvcr.io#nvidia/pytorch:24.01' ]; echo $?)" \
  "$(slurm_enroot_ref registry.example.com/team/image:tag) $(slurm_enroot_ref localhost/image)"

# Stub enroot and srun for running the batch script here. enroot import logs the enroot config it reads,
# sleeps 1 s (so two jobs overlap) and fails when STUB_IMPORT_FAIL is set.
mkdir -p "$T/bin"
cat > "$T/bin/enroot" <<'EOF'
#!/bin/bash
case $1 in
  import) echo "import config=${ENROOT_CONFIG_PATH:-unset} $*" >> "$STUB_LOG"; /bin/sleep 1; [ -z "${STUB_IMPORT_FAIL:-}" ] || exit 1; echo image > "$3" ;;
  list) printf '%s\n' ${STUB_CONTAINERS:-} ;;
  remove) echo "remove $3" >> "$STUB_LOG" ;;
esac
EOF
cat > "$T/bin/srun" <<'EOF'
#!/bin/bash
echo "srun $1" >> "$STUB_LOG"
EOF
chmod +x "$T/bin/enroot" "$T/bin/srun"
# run_batch <job id> [credentials]: runs the batch script as job <id>, its gate already open (with the
# credentials file in it when given); exit status the script's
run_batch() {
  mkdir -p "/tmp/tinkercloud-$1" && touch "/tmp/tinkercloud-$1/go"
  [ -z "${2:-}" ] || cp "$2" "/tmp/tinkercloud-$1/.credentials"
  SLURM_JOB_ID=$1 PATH="$T/bin:$PATH" bash -c "$batch" > "$T/job-$1.out" 2>&1
}
squash=$(slurm_squash "$IMAGE"); base=$((900000 + $$ % 50000))

# catches: two jobs of one image on an empty cache each importing it (or racing on one file)
export STUB_LOG=$T/cache.log; : > "$STUB_LOG"
run_batch $base & run_batch $((base + 1)) & wait
imports=$(grep -c '^import' "$STUB_LOG"); starts=$(grep -c "^srun --container-image=$squash" "$STUB_LOG")
expect cache-imports-once "$([ "$imports" = 1 ] && [ "$starts" = 2 ] && [ -s "$squash" ]; echo $?)" "imports=$imports starts=$starts"

# catches: a failed import leaving a partial .sqsh that every later job would start from
rm -f "$squash"; : > "$STUB_LOG"
STUB_IMPORT_FAIL=1 run_batch $((base + 2)); rc=$?
left=$(find "$SLURM_SQUASH_DIR" -name '*.sqsh*' ! -name '*.lock')
expect cache-failed-import "$([ $rc != 0 ] && [ -z "$left" ] && ! grep -q '^srun --container-image' "$STUB_LOG"; echo $?)" \
  "rc=$rc left: $left"

# catches: an import that reads only the deploy's credentials file, so a user's own enroot credentials on the
# node are lost when the cluster file gives none
rm -f "$squash"; : > "$STUB_LOG"
run_batch $((base + 4)); rm -f "$squash"
echo "machine r login u password p" > "$T/batch-creds"; run_batch $((base + 5)) "$T/batch-creds"
expect cache-user-enroot-config "$(grep -q '^import config=unset ' "$STUB_LOG" && grep -q "^import config=/tmp/tinkercloud-$((base + 5)) " "$STUB_LOG" \
  && [ ! -e "/tmp/tinkercloud-$((base + 5))" ]; echo $?)" "$(grep '^import' "$STUB_LOG" | cut -c1-60 | tr '\n' ' ')"

# catches: containers of earlier jobs piling up on the node, and the removal reaching another deployment's
echo image > "$squash"; : > "$STUB_LOG"
STUB_CONTAINERS="pyxis_tc-test_11 pyxis_tc-test_$((base + 3)) pyxis_tc-testX_12 pyxis_tc-test_extra" run_batch $((base + 3))
expect batch-removes-old-containers "$([ "$(grep '^remove' "$STUB_LOG")" = 'remove pyxis_tc-test_11' ]; echo $?)" "$(grep '^remove' "$STUB_LOG" | tr '\n' ' ')"

# --- submitting --------------------------------------------------------------------------------------------
# The SL stub: sbatch prints job 77. The state query runs its own login-node script here, against a stub
# squeue that answers with the next of the states given to submit: a state, nothing once they run out, FAIL
# (a controller timeout), GONE (squeue's "Invalid job id"), WARN (a warning on stderr, then RUNNING) or HUP
# (the deploy gets SIGHUP, as from a closed terminal). sbatch prints STUB_SBATCH_OUT (default the id 77). The
# launcher check prints STUB_UP_ERR on stderr when it fails.
# The gate step fails when STUB_GATE_RC is 1; the launcher check passes when STUB_UP is 1; STUB_LOGIN_FAIL
# fails every state query at the login transport. A command into the container runs here (stub srun).
mkdir -p "$T/sqbin" "$T/xbin"
cat > "$T/sqbin/squeue" <<EOF
#!/bin/bash
first=\$(head -1 "$T/states"); sed -i 1d "$T/states"
case \$first in
  FAIL) echo "slurm_load_jobs error: Socket timed out on send/recv operation" >&2; exit 1 ;;
  GONE) echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1 ;;
  WARN) echo "squeue: warning: stale configuration" >&2; echo RUNNING ;;
  HUP) kill -HUP "\$(cat "$T/submit.pid")"; echo PENDING ;;
  *) [ -z "\$first" ] || echo "\$first" ;;
esac
EOF
cat > "$T/xbin/srun" <<'EOF'
#!/bin/bash
while [ $# -gt 0 ] && [ "$1" != bash ]; do shift; done
exec "$@"
EOF
chmod +x "$T/sqbin/squeue" "$T/xbin/srun"
SL() {
  echo "$1" >> "$T/sl.log"
  case $1 in
    sbatch*) cat > "$T/sbatch.in"; printf '%b\n' "${STUB_SBATCH_OUT:-77}" ;;
    *"squeue -h -j"*)
      [ -z "${STUB_LOGIN_FAIL:-}" ] || return 255
      PATH="$T/sqbin:$PATH" bash -c "$1" ;;
    *":exec --container-writable bash -c"*) PATH="$T/xbin:$PATH" bash -c "$1" ;;
    "squeue -h -u"*) printf '%s' "$STUB_QUEUE" ;;
    *"/tmp/tinkercloud-77"*) cat > "$T/gate.in"; return "${STUB_GATE_RC:-0}" ;;
    *"test -d $LAUNCH_DIR"*) [ "${STUB_UP:-0}" = 1 ] || { echo "${STUB_UP_ERR:-}" >&2; return 1; } ;;
    "scancel 77") echo cancelled >> "$T/scancel.log" ;;
    *) echo "unexpected SL call: $1" >&2; return 1 ;;
  esac
}
# submit <states...>: slurm_submit in a subshell with the job reading <states> in turn; sets out and rc
submit() {
  : > "$T/sl.log"; : > "$T/scancel.log"; printf '%s\n' "$@" > "$T/states"
  out=$( echo "$BASHPID" > "$T/submit.pid"; slurm_submit 2>&1 ); rc=$?
}
printf 'machine registry.example.com login oauth2 password s3cr3t-registry-token\n' > "$T/creds"

# catches: the registry password written into the batch script, which Slurm keeps (scontrol write batch_script)
SLURM_REGISTRY_CREDENTIALS=$T/creds STUB_UP=1 submit PENDING RUNNING RUNNING
expect batch-holds-no-credentials "$([ $rc = 0 ] && [ -s "$T/sbatch.in" ] && ! grep -q 's3cr3t' "$T/sbatch.in" \
  && grep -q 's3cr3t' "$T/gate.in"; echo $?)" "rc=$rc $out"
# catches: sbatch's default --export=ALL, which carries the login node's environment into the container
expect sbatch-export-none "$(grep -qx 'sbatch --parsable --export=NONE' "$T/sl.log" \
  && grep -qx 'export SLURM_EXPORT_ENV=ALL' "$T/sbatch.in"; echo $?)" "$(grep sbatch "$T/sl.log")"

# catches: two deploys of one POD started together, whose jobs run at once with two state servers on one directory
expect batch-runs-one-job-of-a-name "$(grep -qx '#SBATCH --dependency=singleton' "$T/sbatch.in" && grep -qx "#SBATCH --job-name=$POD" "$T/sbatch.in"; echo $?)" "$(grep SBATCH "$T/sbatch.in")"

# catches: a job that failed before it ran read as still pending for 10 min, and left in the queue
STUB_UP=1 submit PENDING FAILED
polls=$(grep -c 'squeue -h -j' "$T/sl.log")
expect submit-ended-job-cancelled "$([ $rc != 0 ] && [[ "$out" == *"ended before it ran (FAILED)"* ]] && [ "$polls" = 2 ] \
  && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc polls=$polls $out"

# catches: a job that left the queue (squeue: "Invalid job id") read as a failed call, polled until 3 tries
STUB_UP=1 submit PENDING GONE GONE GONE
polls=$(grep -c 'squeue -h -j' "$T/sl.log")
expect submit-left-queue-ended "$([ $rc != 0 ] && [[ "$out" == *"ended before it ran (ended)"* ]] && [ "$polls" = 2 ] && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc polls=$polls $out"

# catches: a warning squeue prints on stderr read into the state, which cancelled a running job
STUB_UP=1 submit PENDING WARN
expect submit-state-ignores-stderr "$([ $rc = 0 ] && [ ! -s "$T/scancel.log" ]; echo $?)" "rc=$rc $out"

# catches: a gate step that fails, leaving the job waiting on its gate until its time limit
STUB_GATE_RC=1 submit RUNNING
expect submit-gate-failure-cancelled "$([ $rc != 0 ] && [[ "$out" == *"gate"* ]] && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc $out"

# catches: a launcher that never comes up, leaving the job holding its node after the deploy gave up
mapfile -t running < <(yes RUNNING | head -400)
# (and its cause hidden: the last attempt's error must reach the message)
STUB_UP=0 STUB_UP_ERR="pyxis: error: unknown option" submit "${running[@]}"
expect submit-launcher-timeout-cancelled "$([ $rc != 0 ] && [[ "$out" == *"not up after 60 min, last error: pyxis: error: unknown option"* ]] \
  && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc ${out: -200}"

# catches: a closed terminal (SIGHUP) ending the deploy with its job left holding the node
STUB_UP=1 submit PENDING HUP RUNNING
expect submit-hangup-cancelled "$([ $rc != 0 ] && [[ "$out" == *"interrupted"* ]] && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc $out"

# catches: a login banner before sbatch's id read as no id, which left the submitted job queued; and output with
# no id at all failing without saying a job may be queued
STUB_UP=1 STUB_SBATCH_OUT='Welcome to login1\n77' submit RUNNING; rc_banner=$rc
STUB_SBATCH_OUT='Welcome to login1' submit RUNNING
expect submit-job-id-from-output "$([ $rc_banner = 0 ] && [ $rc != 0 ] && [[ "$out" == *"may be queued"* ]]; echo $?)" "banner rc=$rc_banner; no id rc=$rc $out"

# catches: a login call failing while polling, which under set -e ended the deploy with no message
STUB_LOGIN_FAIL=1 submit RUNNING
expect submit-login-failure-reported "$([ $rc != 0 ] && [[ "$out" == *"ERROR: could not read job 77's state"* ]] && [ -s "$T/scancel.log" ]; echo $?)" "rc=$rc $out"

# catches: one failed state query read as the job's end, which cancelled a job that was still importing
STUB_UP=1 submit PENDING FAIL RUNNING
polls=$(grep -c 'squeue -h -j' "$T/sl.log")
expect submit-query-failure-no-verdict "$([ $rc = 0 ] && [ "$polls" = 3 ] && [ ! -s "$T/scancel.log" ]; echo $?)" "rc=$rc polls=$polls $out"

# --- the transport ----------------------------------------------------------------------------------------
# The launcher runs here on its own LAUNCH_DIR; EX reaches it through SL and the stub srun.
LAUNCH_DIR=$T/launch
bash -c "${SLURM_LAUNCHER//\/tmp\/tinkercloud-launch/$LAUNCH_DIR}" > /dev/null 2>&1 & launcher=$!
JOB=5 POD=tc-test
until [ -d "$LAUNCH_DIR" ]; do /bin/sleep 0.1; done
# catches: stderr folded into stdout (a caller's $(EX ...) then parses error text), or the status dropped
out=$(EX 'echo out; echo err >&2; exit 3' 2> "$T/ex.err"); rc=$?
expect ex-output-and-status "$([ "$out" = out ] && [ "$(cat "$T/ex.err")" = err ] && [ $rc = 3 ]; echo $?)" "rc=$rc out=$out err=$(cat "$T/ex.err")"
# catches: a command that reads no stdin (CP then wrote an empty file), or a copy that changes bytes
head -c 300000 /dev/urandom > "$T/cp.src"; CP "$T/cp.src" "$T/cp.dst"
expect cp-copies-bytes "$(cmp -s "$T/cp.src" "$T/cp.dst"; echo $?)" "$(wc -c < "$T/cp.dst") bytes"
# catches: a command's background child holding the call until it ends (a server boot never returned)
start=$SECONDS; EX "sleep 30 > /dev/null 2>&1 < /dev/null & echo \$! > $T/bg.pid"; took=$((SECONDS - start))
expect ex-leaves-background-running "$([ $took -lt 5 ] && kill -0 "$(cat "$T/bg.pid")"; echo $?)" "took ${took} s"
kill "$(cat "$T/bg.pid")"
# catches: EX_TIMEOUT's bound covering the hand-off, or a wait that ignores it
start=$SECONDS; out=$(EX_TIMEOUT 1 'sleep 6; echo late'); took=$((SECONDS - start))
expect ex-timeout-bounds-the-wait "$([ $took -lt 5 ] && [ -z "$out" ]; echo $?)" "took ${took} s, out=$out"
/bin/sleep 6
left=$(find "$LAUNCH_DIR" -name 'x*')   # catches, too: a timed-out call's files kept for the job's life
expect ex-cleans-up "$([ -z "$left" ]; echo $?)" "left: $left"
kill $launcher; wait $launcher 2>/dev/null

# --- choosing the job --------------------------------------------------------------------------------------
# job_for <code_only> <queue>: slurm_job_for against a queue of "<id> <state>" lines; prints JOB or the refusal
job_for() { STUB_QUEUE=$2; ( slurm_job_for "$1" && echo "JOB=$JOB" ) 2>&1; }
# catches: --code-only taking a pending job (no container yet), or a two-line JOB that breaks every srun;
# and a new deploy beside a pending job of the same name
a=$(job_for 1 ""); b=$(job_for 1 "5 PENDING"); c=$(job_for 1 $'5 RUNNING\n6 RUNNING'); d=$(job_for 1 $'5 RUNNING')
e=$(job_for 0 "5 PENDING"); f=$(job_for 0 "")
expect code-only-job-selection "$([[ "$a" == ERROR* && "$b" == ERROR* && "$c" == ERROR*5*6* && "$d" == JOB=5 \
  && "$e" == ERROR*5* && "$f" == "JOB=" ]]; echo $?)" "none: $a | pending: $b | two: $c | one: $d | new beside pending: $e"

exit $fails
