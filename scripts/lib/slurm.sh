# shellcheck shell=bash
# The slurm target of deploy_tinkercloud.sh: one job on one node holds the deployment, its image run as a
# pyxis + enroot container. The job takes its node whole (--exclusive, --mem=0): the container shares the
# node's PID and network namespaces, so the deploy's pkill and the fixed ports (API_PORT, Ray's) would
# reach any other job on the node.
#
# Every target command goes through a launcher in the job's main step. Slurm ends a step's processes with
# the step (proctrack/cgroup), so a Ray head or a server started from a short `srun` step would die with it;
# the launcher's commands live in the main step and end with the job (`scancel`). EX so keeps the meaning
# it has on a pod: what a command leaves running keeps running.
#
# The cluster's settings come from the cluster file (SLURM_CLUSTER, YAML); slurm_cluster_load lists its keys.

LAUNCH_DIR=/tmp/tinkercloud-launch   # in the container; the launcher makes it, so it marks the launcher up

# slurm_cluster_load <file>: reads the cluster file into SLURM_* variables; refuses a file it cannot read or that is
# not YAML, a file that is not a mapping, a key given twice in a mapping (a merged one included), an unknown
# key, a missing or empty required key, and a value that is not a one-line string. A value YAML reads as anything
# else is refused, not converted: unquoted, `1:00:00` is the integer 3600 (YAML 1.1 base 60), which sbatch would
# read as 3600 minutes.
slurm_cluster_load() {
  local assignments
  assignments=$(python3 - "$1" <<'EOF'
import shlex, sys
import yaml

KEYS = {  # key: (variable, required, meaning)
    "login": ("SLURM_LOGIN", True, "the command that hands its last argument to a POSIX shell on a login node (ssh login1; kubectl exec -i <pod> -- bash -c)"),
    "data_dir": ("SLURM_DATA_DIR", True, "a directory that exists on the compute nodes: the job's output goes there (Slurm drops it when the directory is missing), and a deployment's /data is <data_dir>/<POD>"),
    "squash_dir": ("SLURM_SQUASH_DIR", True, "a directory on the compute nodes for the image cache (.sqsh)"),
    "time_limit": ("SLURM_TIME_LIMIT", True, "the job's --time"),
    "partition": ("SLURM_PARTITION", False, "the job's --partition; absent, the cluster's default"),
    "account": ("SLURM_ACCOUNT", False, "the job's --account; absent, the user's default"),
    "hf_cache_dir": ("SLURM_HF_CACHE_DIR", False, "a compute-node directory in HF_HOME layout"),
    "registry_credentials": ("SLURM_REGISTRY_CREDENTIALS", False, "a local enroot credentials file (netrc) for the image's registry; absent, the import reads the user's own enroot config on the node"),
}
path = sys.argv[1]


def refuse_twice(node, seen):
    """Exits when a mapping anywhere in the composed file, a mapping that `<<` merges included, gives a key twice,
    which safe_load resolves silently to the last value. It reads the nodes as written, before construction merges
    them: a merge's own precedence (a mapping's own key over a merged one, an earlier merge source over a later)
    is no key given twice. Keys compare by tag and text, so `1` and `true` stay two keys. Each node is read once,
    so a mapping that merges itself is read once."""
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, yaml.MappingNode):
        written = [(key.tag, key.value if isinstance(key, yaml.ScalarNode) else repr(key.value)) for key, _ in node.value]
        twice = sorted({text for tag, text in written if written.count((tag, text)) > 1})
        if twice:
            lines = sorted(key.start_mark.line + 1 for key, _ in node.value if key.value in twice)
            sys.exit(f"ERROR: {path}: keys given twice {twice} (lines {lines})")
        children = [child for pair in node.value for child in pair]
    elif isinstance(node, yaml.SequenceNode):
        children = node.value
    else:
        children = []
    for child in children:
        refuse_twice(child, seen)


class Loader(yaml.SafeLoader):
    def construct_document(self, node):
        refuse_twice(node, set())
        return super().construct_document(node)


try:
    with open(path, "rb") as f:  # bytes: PyYAML decodes them, and a bad byte is a YAMLError
        cluster = yaml.load(f, Loader=Loader)
except OSError as e:
    sys.exit(f"ERROR: cannot read the cluster file: {e}")
except yaml.YAMLError as e:
    sys.exit(f"ERROR: {path} is not YAML: {e}")
except RecursionError:  # PyYAML's composer recurses once per level of nesting
    sys.exit(f"ERROR: {path} nests too deep to be a cluster file")
if not isinstance(cluster, dict):
    sys.exit(f"ERROR: {path} is not a mapping of settings")
unknown = sorted(set(cluster) - set(KEYS))
if unknown:
    sys.exit(f"ERROR: {path}: unknown keys {unknown}; the keys are {sorted(KEYS)}")
for key, (var, required, meaning) in KEYS.items():
    value = cluster.get(key)
    if value is None or value == "":
        if required:
            sys.exit(f"ERROR: {path} needs {key}: {meaning}")
        value = ""
    if not isinstance(value, str):
        sys.exit(f"ERROR: {path}: {key} is {value!r}, not a string: quote it")
    if "\n" in value:
        sys.exit(f"ERROR: {path}: {key} is not one line")
    if key.endswith("_dir") and any(c in value for c in " \t,:"):
        sys.exit(f"ERROR: {path}: {key} holds a space, a comma or a colon, which split a mount list")
    print(f"{var}={shlex.quote(value)}")
EOF
) || exit 1
  eval "$assignments"
}

# SL <script>: runs <script> with bash on a login node; this shell's stdin is the script's. SL_TIMEOUT, when
# set, bounds the call in seconds. SLURM_LOGIN hands its last argument to a POSIX shell there, which decodes
# the script: it travels base64-encoded, so neither that shell's parse nor ssh's re-parse can change it.
SL() {
  # shellcheck disable=SC2086  # SLURM_LOGIN is a command with its words
  ${SL_TIMEOUT:+timeout $SL_TIMEOUT} $SLURM_LOGIN "bash -c \"\$(echo $(printf '%s' "$1" | base64 -w0) | base64 -d)\""
}

# slurm_jobs: prints "<id> <state>" for each queued job of the deployment (job name $POD, the login user's).
slurm_jobs() {
  SL "squeue -h -u \"\$(id -un)\" -n '$POD' -o '%i %T'" < /dev/null \
    || { echo "ERROR: could not list jobs through SLURM_LOGIN" >&2; return 1; }
}
# slurm_job_id: prints the deployment's job, which must be the one RUNNING (a PENDING job has no container
# yet); fails, on stderr, otherwise.
slurm_job_id() {
  local jobs running
  jobs=$(slurm_jobs) || return 1
  running=$(awk '$2 == "RUNNING" { print $1 }' <<< "$jobs")
  if [ -z "$running" ]; then
    echo "ERROR: no running job named $POD${jobs:+ (queue: $(tr '\n' ' ' <<< "$jobs"))}" >&2; return 1
  elif [ "$(wc -l <<< "$running")" -gt 1 ]; then
    echo "ERROR: $POD has several running jobs ($(tr '\n' ' ' <<< "$running")); scancel all but one" >&2; return 1
  fi
  printf '%s' "$running"
}
# slurm_job_for <code_only 0|1>: sets JOB to the deployment's job, or exits: a new deployment needs none in
# the queue, --code-only the one RUNNING (slurm_job_id).
slurm_job_for() {
  local jobs
  if [ "$1" = 1 ]; then JOB=$(slurm_job_id) || exit 1; return; fi
  jobs=$(slurm_jobs) || exit 1
  [ -z "$jobs" ] || { echo "ERROR: $POD has jobs in the queue ($(tr '\n' ' ' <<< "$jobs")): redeploy with --code-only, or scancel them first"; exit 1; }
  JOB=""
}

# The pyxis container of job <id>, and the job's gate directory on its node (slurm_batch). Called with the
# literal '$SLURM_JOB_ID', each gives the batch script's own.
_slurm_container() { printf '%s_%s' "$POD" "$1"; }
_slurm_gate() { printf '/tmp/tinkercloud-%s' "$1"; }
# _slurm_in: the srun that runs a command in the running container of job $JOB
_slurm_in() { printf 'srun --jobid=%s --overlap --container-name=%s:exec --container-writable' "$JOB" "$(_slurm_container "$JOB")"; }

# The launcher: the main step's command, in the container. Each <id>.sh in LAUNCH_DIR runs once, with
# <id>.in as stdin when present, stdout in <id>.out, stderr in <id>.err and exit status in <id>.rc. A waiter
# that gave up leaves <id>.gone, and the launcher then removes the files itself.
read -r -d '' SLURM_LAUNCHER <<EOF || true
mkdir -p $LAUNCH_DIR
while :; do
  for f in $LAUNCH_DIR/*.sh; do
    [ -e "\$f" ] || continue
    b=\${f%.sh}; mv "\$f" "\$b.run"
    ( if [ -e "\$b.in" ]; then exec < "\$b.in"; else exec < /dev/null; fi
      setsid -w bash "\$b.run" > "\$b.out" 2> "\$b.err"; echo \$? > "\$b.rc.tmp"; mv "\$b.rc.tmp" "\$b.rc"
      [ ! -e "\$b.gone" ] || rm -f "\$b".* ) &
  done
  sleep 0.2
done
EOF

# _slurm_ex <stdin: 0|1> <command> [seconds]: hands <command> to the launcher and prints its stdout and stderr
# once it ends; the exit status is the command's. With 1, this shell's stdin becomes the command's; with 0 the
# call reads none. [seconds] bounds the wait for the end, not the hand-off: on expiry the command keeps running
# and the call returns 124.
_slurm_ex() {
  local id b64 waiter input=/dev/stdin
  id="x$(date +%s%N)$RANDOM"
  b64=$(printf '%s' "$(pod_cmd "$2")" | base64 -w0)
  waiter="set -e; cd $LAUNCH_DIR"
  if [ "$1" = 1 ]; then waiter+="; (umask 077; cat > $id.in)"; else input=/dev/null; fi
  waiter+="; echo $b64 | base64 -d > $id.tmp; mv $id.tmp $id.sh
set +e; end=\$((SECONDS + ${3:-0}))
until [ -e $id.rc ]; do sleep 0.3; [ ${3:-0} = 0 ] || [ \$SECONDS -lt \$end ] || { touch $id.gone; [ ! -e $id.rc ] || rm -f $id.*; exit 124; }; done
cat $id.out; cat $id.err >&2; rc=\$(cat $id.rc); rm -f $id.*; exit \$rc"
  SL "$(_slurm_in) bash -c '$waiter'" < "$input"
}
EX() { _slurm_ex 0 "$1"; }
EX_STDIN() { _slurm_ex 1 "$1"; }
# the outer bound is for the login transport itself (ssh, srun, entering the container), which has no verdict
EX_TIMEOUT() { SL_TIMEOUT=$(($1 + 120)) _slurm_ex 0 "$2" "$1" || true; }
CP() { EX_STDIN "cat > $2" < "$1"; }

# slurm_squash <image>: the image's file in the squash cache.
slurm_squash() { printf '%s/%s.sqsh' "$SLURM_SQUASH_DIR" "${1//[\/:#@]/_}"; }
# slurm_enroot_ref <image>: the image as enroot names it: a registry host (a first component with a dot or a
# colon, or localhost) is followed by `#`, not `/`.
slurm_enroot_ref() {
  local first=${1%%/*}
  if [[ "$1" == */* && "$1" != *'#'* && ( "$first" == *[.:]* || "$first" == localhost ) ]]; then
    printf '%s#%s' "$first" "${1#*/}"
  else printf '%s' "$1"; fi
}

# slurm_batch: the job's batch script. It waits for its gate directory (slurm_submit writes the registry
# credentials there by a step's stdin, so they never enter Slurm's copy of this script), imports the image into
# the squash cache under a lock when the cache lacks it, removes this deployment's containers of earlier jobs
# (pyxis kept a named container after its job ended: `enroot list` on h1's node, 2026-12-02), and starts the
# launcher in the container. Of two deploys of one POD started together, `singleton` runs the second job after the
# first ends: two state servers on the deployment's one data directory would destroy the data. The cache is keyed by the image reference: a tag pushed again needs its .sqsh
# deleted.
slurm_batch() {
  local env_lines="" kv squash mounts
  for kv in "${TARGET_ENV[@]}"; do env_lines+="export ${kv%%=*}=$(printf '%q' "${kv#*=}")"$'\n'; done
  squash=$(slurm_squash "$IMAGE")
  # each deployment's own /data, as a pod's: the server log, the Ray token and the API key file live there
  mounts="$SLURM_DATA_DIR/$POD:/data${SLURM_HF_CACHE_DIR:+,$SLURM_HF_CACHE_DIR:/data/.cache/huggingface}"
  cat <<EOF
#!/bin/bash
#SBATCH --job-name=$POD
#SBATCH --dependency=singleton
#SBATCH --nodes=1 --ntasks=1 --exclusive --mem=0
#SBATCH --gres=gpu:$GPUS
#SBATCH --time=$SLURM_TIME_LIMIT
#SBATCH --output=$SLURM_DATA_DIR/$POD-%j.out
${SLURM_PARTITION:+#SBATCH --partition=$SLURM_PARTITION}
${SLURM_ACCOUNT:+#SBATCH --account=$SLURM_ACCOUNT}
set -uo pipefail
gate=$(_slurm_gate '$SLURM_JOB_ID')
trap 'rm -rf "\$gate"' EXIT
until [ -e "\$gate/go" ]; do sleep 1; done
mkdir -p $SLURM_DATA_DIR/$POD${SLURM_HF_CACHE_DIR:+/.cache/huggingface}
squash=$squash
if [ ! -s "\$squash" ]; then
  mkdir -p "\$(dirname "\$squash")" && exec 9> "\$squash.lock" && flock -w 3600 9 || { echo "ERROR: no lock on \$squash.lock"; exit 1; }
  if [ ! -s "\$squash" ]; then
    echo "importing $IMAGE into \$squash"
    rm -f "\$squash.\$SLURM_JOB_ID"
    # the registry credentials the deploy gave, else the user's own enroot config
    if ! ( [ ! -e "\$gate/.credentials" ] || export ENROOT_CONFIG_PATH=\$gate
           enroot import -o "\$squash.\$SLURM_JOB_ID" "docker://$(slurm_enroot_ref "$IMAGE")" ); then
      rm -f "\$squash.\$SLURM_JOB_ID"; echo "ERROR: enroot import of $IMAGE failed"; exit 1
    fi
    mv "\$squash.\$SLURM_JOB_ID" "\$squash"
  fi
  exec 9>&-
fi
rm -f "\$gate/.credentials"   # the import was their only reader
enroot list | while read -r c; do
  case \$c in "pyxis_$(_slurm_container '$SLURM_JOB_ID')") ;; "pyxis_$(_slurm_container '')"*) [[ \${c#"pyxis_$(_slurm_container '')"} =~ ^[0-9]+\$ ]] && enroot remove -f "\$c" ;; esac
done
# sbatch --export=NONE sets SLURM_EXPORT_ENV=NONE here, and a step started under it gets no environment at all
# (a probe job's step failed "execve(): bash: No such file or directory", h1, 2026-12-02): the step takes this
# script's. That holds nothing of the login node's, but it holds the user's login environment on the compute
# node (the container had USER, LOGNAME, SHELL and MAIL; h1, 2026-12-02); inside the container the image's PATH
# and LD_LIBRARY_PATH win over it.
export SLURM_EXPORT_ENV=ALL
$env_lines
srun --container-image="\$squash" --container-name=$(_slurm_container '$SLURM_JOB_ID') --container-writable \\
  --container-mounts=$mounts bash -c $(printf '%q' "$SLURM_LAUNCHER")
EOF
}

# slurm_submit: submits the job and waits until its launcher runs; sets JOB. Any failure after sbatch, and an
# interrupt (INT, TERM, HUP: a closed terminal), cancels
# the job, which would otherwise hold its node until its time limit and refuse the next deploy.
slurm_submit() {
  local state="" _slurm_state_failures=0
  local printed
  printed=$(slurm_batch | SL "sbatch --parsable --export=NONE") || { echo "ERROR: sbatch failed"; exit 1; }
  # the last line that is an id: a login shell may print a banner first; a multi-cluster sbatch prints <id>;<cluster>
  JOB=$(grep -E '^[0-9]+(;.*)?$' <<< "$printed" | tail -1); JOB=${JOB%%;*}
  [ -n "$JOB" ] || { echo "ERROR: sbatch printed no job id ('$printed'): a job named $POD may be queued (squeue -n $POD)"; exit 1; }
  echo "    job $JOB; image cache $(slurm_squash "$IMAGE")"
  trap '_slurm_submit_fail "interrupted"' INT TERM HUP   # a SIGKILL leaves the job: scancel it by hand
  for _ in $(seq 1 120); do
    _slurm_job_state
    case $state in
      RUNNING) break ;;
      PENDING|CONFIGURING|"") sleep 5 ;;   # "": no state read yet
      *) _slurm_submit_fail "job $JOB ended before it ran ($state)" ;;
    esac
  done
  [ "$state" = RUNNING ] || _slurm_submit_fail "job $JOB is $state after 10 min"
  local gate; gate=$(_slurm_gate "$JOB")
  if [ -n "$SLURM_REGISTRY_CREDENTIALS" ]; then
    SL "srun --jobid=$JOB --overlap bash -c 'umask 077; mkdir -p $gate; cat > $gate/.credentials; touch $gate/go'" \
      < "$SLURM_REGISTRY_CREDENTIALS" || _slurm_submit_fail "could not open job $JOB's gate"
  else
    SL "srun --jobid=$JOB --overlap bash -c 'mkdir -p $gate; touch $gate/go'" < /dev/null || _slurm_submit_fail "could not open job $JOB's gate"
  fi
  local up_err; up_err=$(mktemp)
  echo "==> waiting for the container (an image the cache lacks is imported first: 22 GB took 21 min, h1, 2026-12-02)"
  for _ in $(seq 1 360); do
    # entering a container the job has not started yet fails at once (rc 1; h1, 2026-12-02)
    SL "$(_slurm_in) test -d $LAUNCH_DIR" 2> "$up_err" < /dev/null \
      && { trap - INT TERM HUP; rm -f "$up_err"; return 0; }
    _slurm_job_state
    [ "$state" = RUNNING ] || _slurm_submit_fail "job $JOB ended before its launcher ran ($state)$(_slurm_last "$up_err")"
    sleep 10
  done
  _slurm_submit_fail "the launcher of job $JOB is not up after 60 min$(_slurm_last "$up_err")"
}
# _slurm_job_state: sets state to the job's, `ended` once it left the queue (squeue prints nothing, or refuses
# the id as invalid). Any other failure of the call is no verdict and keeps the last state; three in a row end
# the deploy.
_slurm_job_state() {
  local read
  if read=$(SL "e=\$(mktemp); out=\$(squeue -h -j $JOB -o %T 2> \"\$e\"); rc=\$?; err=\$(cat \"\$e\"); rm -f \"\$e\"
[ \$rc = 0 ] && echo \"\${out:-ended}\" && exit 0
grep -q 'Invalid job id' <<< \"\$err\" && echo ended && exit 0
echo \"\$err\" >&2; exit 3" < /dev/null); then
    state=$read; _slurm_state_failures=0; return
  fi
  _slurm_state_failures=$((${_slurm_state_failures:-0} + 1))
  [ "$_slurm_state_failures" -lt 3 ] || _slurm_submit_fail "could not read job $JOB's state through SLURM_LOGIN (3 tries)"
}
# _slurm_last <file>: ", last error: <its last 3 lines>", or nothing for an empty file
_slurm_last() { [ ! -s "$1" ] || printf ', last error: %s' "$(tail -3 "$1" | tr '\n' ' ')"; }
_slurm_submit_fail() {
  echo "ERROR: $1 (output: $SLURM_DATA_DIR/$POD-$JOB.out on its node); cancelling job $JOB"
  SL "scancel $JOB" < /dev/null || echo "ERROR: scancel $JOB failed: if squeue -j $JOB still lists it, cancel it by hand"
  exit 1
}
