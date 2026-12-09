# shellcheck shell=bash
# run_tree <root> <dest> <before> <path>...: build in <dest> the tree a test run executes from the checkout
# <root>, and print the paths it holds, one per line. <before> empty: each <path> as the working tree has it.
# <before> a commit: each path under tests/ as the working tree has it, and every other path as `git archive`
# gives it at that commit (modes and links included; a path absent there is left out), so the run shows
# whether a new test fails on the code before a change. A directory among the other paths keeps the commit's
# code and takes its <name>_test.py files from the working tree: tests that sit beside their code are tests.
# A file such a test reads (a fixture, a conftest.py) is as at the commit.
# Returns 1 for a <before> that names no commit.
run_tree() {
  local root=$1 dest=$2 before=$3 p
  shift 3
  local now=() code=()
  mkdir -p "$dest"
  if [ -z "$before" ]; then
    now=("$@")
  else
    git -C "$root" rev-parse -q --verify "$before^{commit}" >/dev/null \
      || { echo "ERROR: BEFORE=$before names no commit in $root" >&2; return 1; }
    for p in "$@"; do
      case "$p" in
        tests|tests/*) now+=("$p") ;;
        *) git -C "$root" cat-file -e "$before:$p" 2>/dev/null && code+=("$p") ;;
      esac
    done
  fi
  if [ ${#now[@]} -gt 0 ]; then
    tar -C "$root" -cf - --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' "${now[@]}" \
      | tar -C "$dest" -xf - || return 1
  fi
  if [ ${#code[@]} -gt 0 ]; then
    git -C "$root" archive --format=tar "$before" -- "${code[@]}" | tar -C "$dest" -xf - || return 1
    for p in "${code[@]}"; do
      [ -d "$dest/$p" ] || continue
      find "$dest/$p" -name '*_test.py' -delete
      [ -d "$root/$p" ] || continue
      (cd "$root" && find "$p" -name '*_test.py' -print0 | tar -cf - --null -T -) | tar -C "$dest" -xf - || return 1
    done
    echo "==> code as at $before (${code[*]}), tests as now" >&2
  fi
  printf '%s\n' "${now[@]}" "${code[@]}"
}
