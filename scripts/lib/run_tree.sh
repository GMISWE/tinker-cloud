# shellcheck shell=bash
# run_tree <root> <dest> <before> <path>...: build in <dest> the tree a test run executes from the checkout
# <root>, and print the paths it holds, one per line. <before> empty: each <path> as the working tree has it.
# <before> a commit: each path under tests/, or that ends in /tests, as the working tree has it, and every other path as `git archive`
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
        tests|tests/*|*/tests) now+=("$p") ;;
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

# require_checkout <root>: return 1, naming <root>, unless it is the top of a git checkout with a commit
require_checkout() {
  # a prefix: <root> lies inside another repository, whose HEAD is not the commit of this tree
  git -C "$1" rev-parse -q --verify HEAD > /dev/null && [ -z "$(git -C "$1" rev-parse --show-prefix)" ] \
    || { echo "ERROR: $1 is not a git checkout with a commit; a run names the commit it pushes" >&2; return 1; }
}

# tree_commit <root> <before> <path>...: print the commit of the tree run_tree builds from the same arguments:
# HEAD's short hash, with "+dirty" when a path the working tree gives differs from HEAD. <before> a commit:
# "code <before>, tests <HEAD>", where only the tests (tests/, and the *_test.py files of the other paths) can
# make HEAD dirty, because the code comes from <before>. An untracked or ignored file makes it dirty too, since
# run_tree copies it; the caches run_tree leaves out do not. Returns 1 for a <root> that is not the top of a
# checkout with a commit, or whose status cannot be read.
tree_commit() {
  local root=$1 before=$2 head p changed
  shift 2
  local now=()
  require_checkout "$root" || return 1
  head=$(git -C "$root" rev-parse --short HEAD)
  if [ -z "$before" ]; then
    now=("$@")
  else
    for p in "$@"; do
      case "$p" in
        tests|tests/*|*/tests) now+=("$p") ;;
        *) now+=(":(glob)$p/**/*_test.py") ;;
      esac
    done
  fi
  changed=$(git -C "$root" status --porcelain --untracked-files=all --ignored -- "${now[@]}" \
    ':(exclude,glob)**/__pycache__/**' ':(exclude,glob)**/*.pyc' ':(exclude,glob)**/.pytest_cache/**') \
    || { echo "ERROR: git status failed in $root; the commit of its tree is unknown" >&2; return 1; }
  [ -z "$changed" ] || head+=+dirty
  if [ -z "$before" ]; then echo "$head"; else echo "code $(git -C "$root" rev-parse --short "$before^{commit}"), tests $head"; fi
}
