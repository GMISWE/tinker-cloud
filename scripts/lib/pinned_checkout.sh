#!/usr/bin/env bash
# Moves an image's source checkout to the fork commit pinned in <pin-file>
# (shell assignments FORK=<url>, IMAGE=<the image's own commit of that checkout>, COMMIT=<sha>).
# The first run requires the checkout's HEAD to be IMAGE and records it inside the checkout's
# .git, so a redeploy, with HEAD already moved, checks the record instead. Fails, leaving HEAD
# where it was, when the image commit is not IMAGE, the pinned commit cannot be fetched, or it
# does not descend from IMAGE. Tracked files end as COMMIT's.
#   pinned_checkout.sh <repo> <pin-file>
set -euo pipefail
repo="${1:?usage: pinned_checkout.sh <repo> <pin-file>}"
pin="${2:?usage: pinned_checkout.sh <repo> <pin-file>}"
# shellcheck source=/dev/null
. "$pin"
: "${FORK:?pin sets FORK}" "${IMAGE:?pin sets IMAGE}" "${COMMIT:?pin sets COMMIT}"
record="$repo/.git/tinkercloud-image-commit"
if [ ! -f "$record" ]; then
  head="$(git -C "$repo" rev-parse HEAD)"
  [ "$head" = "$IMAGE" ] \
    || { echo "$pin: the image's HEAD of $repo is $head, the pin's IMAGE is $IMAGE" >&2; exit 1; }
  echo "$head" > "$record"
fi
recorded="$(cat "$record")"
[ "$recorded" = "$IMAGE" ] \
  || { echo "$pin: the image's commit of $repo was recorded as $recorded, the pin's IMAGE is $IMAGE" >&2; exit 1; }
git -C "$repo" fetch --no-tags --quiet "$FORK" "$COMMIT" \
  || { echo "$pin: cannot fetch $COMMIT from $FORK" >&2; exit 1; }
git -C "$repo" merge-base --is-ancestor "$IMAGE" "$COMMIT" \
  || { echo "$pin: $COMMIT does not descend from the image's commit $IMAGE" >&2; exit 1; }
git -C "$repo" checkout --quiet --force --detach "$COMMIT"
echo "$repo at $COMMIT ($FORK; image commit $IMAGE)"
