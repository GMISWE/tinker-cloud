#!/usr/bin/env bash
# A package pinned with `==` in .github/server-requirements.txt that scripts/lib/setup_container.sh also installs at
# an exact version is installed at the same version, so CI tests that package at the pod's version (the image's
# own packages: scripts/pod_state.sh). setup_container.sh cannot
# read the pin file: the code bundle a deploy copies to the pod does not carry .github/. One line per package setup
# pins, `ok <package>` or `not ok <package>`; exit 1 if any is not ok, or if no package is pinned in both.
#
#   scripts/lib/setup_pins_test.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
fails=0 checked=0
while IFS= read -r pin; do
  name=${pin%%==*}
  installed=$(grep -oE "'$name==[^']+'" "$root/scripts/lib/setup_container.sh" | tr -d "'" | sort -u || true)
  [ -n "$installed" ] || continue
  checked=$((checked + 1))
  if [ "$installed" = "$pin" ]; then echo "ok $name"; else echo "not ok $name: CI pins $pin, setup installs $installed"; fails=1; fi
done < <(grep -oE '^[A-Za-z0-9_.-]+==[^ #;]+' "$root/.github/server-requirements.txt")
[ "$checked" -gt 0 ] || { echo "not ok: setup_container.sh installs no CI-pinned package at an == version"; exit 1; }
exit $fails
