#!/usr/bin/env bash
# Moves the automodel image's Automodel checkout to the fork commit pinned in <pin-file>
# (shell assignments FORK=<url>, IMAGE=<the image's own Automodel commit>, COMMIT=<sha>).
# The first run requires the checkout's HEAD to be IMAGE and records it inside the checkout's
# .git, so a redeploy, with HEAD already moved, checks the record instead. Fails, leaving HEAD
# where it was, when the image commit is not IMAGE, the pinned commit cannot be fetched, or it
# does not descend from IMAGE. Tracked files end as COMMIT's.
#   automodel_checkout.sh <repo> <pin-file>
set -euo pipefail
repo="${1:?usage: automodel_checkout.sh <repo> <pin-file>}"
pin="${2:?usage: automodel_checkout.sh <repo> <pin-file>}"
# shellcheck source=/dev/null
. "$pin"
: "${FORK:?pin sets FORK}" "${IMAGE:?pin sets IMAGE}" "${COMMIT:?pin sets COMMIT}"
record="$repo/.git/tinkercloud-image-commit"
if [ ! -f "$record" ]; then
  head="$(git -C "$repo" rev-parse HEAD)"
  [ "$head" = "$IMAGE" ] \
    || { echo "automodel pin: the image's Automodel HEAD is $head, the pin's IMAGE is $IMAGE" >&2; exit 1; }
  echo "$head" > "$record"
fi
recorded="$(cat "$record")"
[ "$recorded" = "$IMAGE" ] \
  || { echo "automodel pin: the image's Automodel commit was recorded as $recorded, the pin's IMAGE is $IMAGE" >&2; exit 1; }
git -C "$repo" fetch --no-tags --quiet "$FORK" "$COMMIT" \
  || { echo "automodel pin: cannot fetch $COMMIT from $FORK" >&2; exit 1; }
git -C "$repo" merge-base --is-ancestor "$IMAGE" "$COMMIT" \
  || { echo "automodel pin: $COMMIT does not descend from the image's Automodel commit $IMAGE" >&2; exit 1; }
git -C "$repo" checkout --quiet --force --detach "$COMMIT"
echo "automodel at $COMMIT ($FORK; image commit $IMAGE)"
