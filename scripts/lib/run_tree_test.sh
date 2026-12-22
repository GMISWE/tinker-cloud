#!/usr/bin/env bash
# Cases for run_tree of scripts/lib/run_tree.sh, on a throwaway git checkout. Each case names the bug it
# alone catches. One line per case, `ok <case>` or `not ok <case>`; exit 1 if any case is not ok.
#
#   scripts/lib/run_tree_test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=scripts/lib/run_tree.sh
. "$here/run_tree.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
is() {  # <case> <want> <got>
  if [ "$2" = "$3" ]; then echo "ok $1"; else echo "not ok $1: want '$2', got '$3'"; fails=1; fi
}
read_or_absent() { cat "$1" 2>/dev/null || echo ABSENT; }

R=$T/repo
mkdir -p "$R/training" "$R/tests" "$R/scripts"
git -C "$R" init -q
echo old > "$R/training/changed.py"; echo here > "$R/training/gone.py"; echo mod > "$R/training/moved.py"
printf '#!/bin/sh\n' > "$R/training/run.sh"; chmod +x "$R/training/run.sh"
echo old > "$R/tests/test_x.py"; echo old > "$R/scripts/tool.sh"
mkdir -p "$R/ext/tests"; echo old > "$R/ext/tests/test_e.py"
mkdir -p "$R/training/sub"
echo old > "$R/training/sub/changed_test.py"; echo old > "$R/training/gone_test.py"; echo old > "$R/training/fixture.yaml"
git -C "$R" add -A && git -C "$R" -c user.name=t -c user.email=t@t commit -qm base
echo new > "$R/training/changed.py"; rm "$R/training/gone.py"; echo added > "$R/training/added.py"
git -C "$R" mv training/moved.py training/renamed.py; rm "$R/training/run.sh"
echo new > "$R/tests/test_x.py"; echo new > "$R/scripts/tool.sh"; echo s > "$R/scripts/new_tool.sh"
echo new > "$R/training/sub/changed_test.py"; rm "$R/training/gone_test.py"; echo new > "$R/training/added_test.py"
echo new > "$R/training/fixture.yaml"; echo new > "$R/ext/tests/test_e.py"

out=$(run_tree "$R" "$T/now" "" training tests scripts/tool.sh 2>/dev/null)
is "no before ships the working tree (a run that reverted without BEFORE)" new "$(read_or_absent "$T/now/training/changed.py")"

out=$(run_tree "$R" "$T/b" HEAD training tests scripts/tool.sh scripts/new_tool.sh 2>/dev/null); rc=$?
is "a script added since is left out, not a failed run (the tar of a missing path stopped every such run)" \
   "0 ABSENT" "$rc $(read_or_absent "$T/b/scripts/new_tool.sh")"
is "the printed paths omit what the tree lacks (the caller's tar would fail on it)" \
   "tests training scripts/tool.sh" "$(paste -sd' ' <<< "$out")"
is "a changed source file is as at the commit (a run that shipped the new code)" old "$(read_or_absent "$T/b/training/changed.py")"
is "a file deleted since is back (the old code missing a module)" here "$(read_or_absent "$T/b/training/gone.py")"
is "a file added since is gone (new code left beside the old)" ABSENT "$(read_or_absent "$T/b/training/added.py")"
is "a renamed file is back under its old name (a rename dropped both names)" mod "$(read_or_absent "$T/b/training/moved.py")"
is "a file comes back with its mode (a script restored without its x bit)" yes "$([ -x "$T/b/training/run.sh" ] && echo yes || echo no)"
is "a named script is as at the commit (a script under test left new)" old "$(read_or_absent "$T/b/scripts/tool.sh")"
is "the tests stay as they are now (the new test reverted with the code)" new "$(read_or_absent "$T/b/tests/test_x.py")"
is "a test beside its code stays as it is now (the old test passing on the old code)" new "$(read_or_absent "$T/b/training/sub/changed_test.py")"
is "a test added beside its code is there (a new test reported as file not found)" new "$(read_or_absent "$T/b/training/added_test.py")"
is "a test deleted beside its code is gone (a removed test running again)" ABSENT "$(read_or_absent "$T/b/training/gone_test.py")"
is "a file a test reads beside the code is as at the commit (the stated limit of a BEFORE run)" old "$(read_or_absent "$T/b/training/fixture.yaml")"

run_tree "$R" "$T/e" HEAD ext/tests > /dev/null 2>&1
is "a tests directory inside another stays as it is now (the old test passing on the old code)" new "$(read_or_absent "$T/e/ext/tests/test_e.py")"

if run_tree "$R" "$T/bad" no-such-ref training >/dev/null 2>&1; then
  echo "not ok a ref that names no commit stops the run (a typo running the new code): returned 0"; fails=1
else
  echo "ok a ref that names no commit stops the run (a typo running the new code)"
fi
exit $fails
