#!/usr/bin/env bash
# Cases for the commit scripts/pod_pytest.sh records (tree_commit of scripts/lib/run_tree.sh) and for TREE=<dir>.
# A stub kubectl on PATH unpacks the pushed tarball into a directory and answers pytest with one passed test.
# One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/pod_pytest_tree_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=scripts/lib/run_tree.sh
. "$here/run_tree.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
is() {  # <case> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
commit() { git -C "$R" -c user.name=t -c user.email=t@t commit -qam "$1"; git -C "$R" rev-parse --short HEAD; }

# a checkout with every path pod_pytest.sh pushes
R=$T/repo
mkdir -p "$R/training" "$R/tests" "$R/scripts" "$R/gates" "$R/lift" "$R/docs"
echo a > "$R/training/x.py"; echo a > "$R/lift/l_test.py"; echo 'run("scripts/tool.sh")' > "$R/tests/test_x.py"
echo theirs > "$R/scripts/tool.sh"; touch "$R/pyproject.toml" "$R/gates/g" "$R/docs/d"
git -C "$R" init -q && git -C "$R" add -A
c1=$(commit one)
echo b > "$R/training/x.py"
c2=$(commit two)

# 2026-12-21: a run's commit was written from memory three times, wrongly (3cbc0e4 for 25f7747)
is "a clean tree is its HEAD" "$c2" "$(tree_commit "$R" "" training tests)"
echo c > "$R/training/x.py"
is "a pushed path that differs from HEAD marks it dirty" "$c2+dirty" "$(tree_commit "$R" "" training tests)"
is "  a path not pushed does not" "$c2" "$(tree_commit "$R" "" tests)"
is "BEFORE names both commits, and changed code, pushed as at BEFORE, leaves the tests clean" \
   "code $c1, tests $c2" "$(tree_commit "$R" "$c1" training tests)"
echo b > "$R/lift/l_test.py"
is "  a changed test beside its code marks the tests dirty" "code $c1, tests $c2+dirty" "$(tree_commit "$R" "$c1" lift tests)"
git -C "$R" checkout -q -- lift
echo "*.log" > "$R/.git/info/exclude"; touch "$R/tests/run.log"
is "a pushed file git ignores marks it dirty" "$c2+dirty" "$(tree_commit "$R" "" tests)"
rm "$R/tests/run.log"; mkdir "$R/tests/__pycache__"; touch "$R/tests/__pycache__/x.pyc" "$R/tests/new.py"
git -C "$R" config status.showUntrackedFiles no
is "  so does an untracked one the user's git config hides" "$c2+dirty" "$(tree_commit "$R" "" tests)"
rm "$R/tests/new.py"
is "  a cache the push leaves out does not" "$c2" "$(tree_commit "$R" "" tests)"
cp "$R/.git/index" "$T/index"; echo broken > "$R/.git/index"
tree_commit "$R" "" tests > /dev/null 2>&1
is "a status git cannot read is refused, not called clean" 1 $?
cp "$T/index" "$R/.git/index"
mkdir -p "$R/docs/copy/tests"
tree_commit "$R/docs/copy" "" tests > /dev/null 2>&1
is "a plain directory inside a checkout is refused" 1 $?
tree_commit "$T" "" training > /dev/null 2>&1
is "a directory that is no checkout is refused" 1 $?

mkdir -p "$T/bin" "$T/pod" "$T/home"
cat > "$T/bin/kubectl" <<'STUB'
#!/usr/bin/env bash
case "$*" in
  *" version "*) ;;
  *" cp "*) cp "${@: -2:1}" "$FAKE_POD/code.tgz" ;;
  *" sha256sum "*) sha256sum "$FAKE_POD/code.tgz" ;;
  *"tar -C"*) mkdir -p "$FAKE_POD/app" && tar -C "$FAKE_POD/app" -xzf "$FAKE_POD/code.tgz" ;;
  *importlib.metadata*) echo 0.1.0 ;;
  *"python -m pytest"*) echo "collected 1 item"; echo "1 passed in 0.01s" ;;
  *"rm -rf"*) ;;
  *) echo "stub kubectl: unexpected $*" >&2; exit 1 ;;
esac
STUB
chmod +x "$T/bin/kubectl"
tests=tests
run() {  # [VAR=value...]: this checkout's pod_pytest.sh on pod p; prints what it says
  rm -rf "$T/pod/app" "$T/pod/code.tgz"
  env -i USER=u PATH="$T/bin:$PATH" HOME="$T/home" KUBECONFIG=/k NS=ns FAKE_POD="$T/pod" "$@" \
    bash "$here/../pod_pytest.sh" p "$tests" 2>&1
}
log_line() { tail -1 "$T/home/.cache/tinkercloud/pod_pytest.log"; }
out=$(run TREE="$R")
is "the push line names the commit" 1 "$(grep -c "^==> p:.* (commit $c2+dirty, sha " <<< "$out")"
is "  and so does the log" 1 "$(log_line | grep -c " p $c2+dirty TREE=$R tests | 1 passed")"
# the pr-review recipe laid our scripts/ over a pull request's worktree by hand to run its tree under our script
is "TREE pushes that checkout's code" c "$(cat "$T/pod/app/training/x.py")"
is "  and the scripts its tests name from it" theirs "$(cat "$T/pod/app/scripts/tool.sh")"
git -C "$R" checkout -q -- . && rm "$R/scripts/tool.sh"
is "a script a test names, deleted and not committed, marks it dirty" 1 "$(run TREE="$R" | grep -c "(commit $c2+dirty, ")"
run TREE="$R" BEFORE="$c1" > /dev/null
is "  under BEFORE the run gets it from that commit" theirs "$(cat "$T/pod/app/scripts/tool.sh" 2>&1)"
git -C "$R" checkout -q -- .
is "  and with it back the tree is clean" 1 "$(run TREE="$R" | grep -c "(commit $c2, ")"
mkdir -p "$T/plain/tests"
out=$(run TREE="$T/plain")
is "a TREE that is no checkout, with paths missing, is named" 1 "$(grep -c "^ERROR: $T/plain is not a git checkout" <<< "$out")"
is "a TREE that is no git checkout stops before the push" "no push" "$([ -e "$T/pod/code.tgz" ] && echo pushed || echo "no push")"
is "  and logs no commit" 1 "$(log_line | grep -c " p - TREE=$T/plain tests | no run")"
cp -r "$R" "$T/export" && rm -rf "$T/export/.git"
run TREE="$T/export" > /dev/null
is "a full tree without its .git is refused, and the log holds - for its commit" 1 \
  "$(log_line | grep -c " p - TREE=$T/export tests | no run")"
run TREE="$T/none" > /dev/null
is "a TREE that does not exist logs the stop" 1 "$(log_line | grep -c " p - TREE=$T/none tests | no run")"

# a run of the extension's tests that reads as a verdict on this tree's Rust source
tests=state-client/tests
run TREE="$R" > /dev/null
is "a run of the extension's tests names the installed version" 1 \
  "$(log_line | grep -c "| 1 passed in 0.01s; against the installed tinkercloud-state-client 0.1.0")"
is "  and refuses BEFORE, which cannot revert it" 1 "$(run TREE="$R" BEFORE="$c1" | grep -c "^ERROR: BEFORE cannot revert")"
exit "$fails"
