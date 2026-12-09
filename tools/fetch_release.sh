#!/usr/bin/env bash
# Download dataset files attached to a GitHub release of this repo into data/raw/<tag>/,
# rejoining split parts (name.zip.part00, part01, ...) into name.zip.
#   tools/fetch_release.sh [tag]      (default tag: datasets-aalto)
set -euo pipefail
TAG="${1:-datasets-aalto}"
REPO="${REPO:-humanisechisel/stylometry}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw/$TAG"
mkdir -p "$DEST"
gh api "repos/$REPO/releases/tags/$TAG" --jq '.assets[] | "\(.id) \(.name) \(.size)"' |
while read -r id name size; do
  if [ -f "$DEST/$name" ] && [ "$(stat -c %s "$DEST/$name")" = "$size" ]; then continue; fi
  echo "downloading $name ($size bytes)"
  gh api -H "Accept: application/octet-stream" "repos/$REPO/releases/assets/$id" > "$DEST/$name.tmp"
  mv "$DEST/$name.tmp" "$DEST/$name"
done
cd "$DEST"
for first in *.part00 *.part000 *.part001 *.001; do
  [ -e "$first" ] || continue
  base="${first%.*}"
  [ -e "$base" ] && continue
  cat "$base".* > "$base"
  echo "joined $base"
done
ls -la "$DEST"
