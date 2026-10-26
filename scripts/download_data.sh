#!/usr/bin/env bash
# Download the raw data from the GitHub release, verify it, and unpack it into data/.
#
#     bash scripts/download_data.sh            # everything (~3.4 GB download)
#     bash scripts/download_data.sh pilot2     # only some: dataset, pilot, pilot2, calib
#
# Needs the GitHub CLI (`gh auth login`) while the repo is private.
set -euo pipefail
REPO="0Advi/introspective-perception"
TAG="data-v1"
cd "$(dirname "$0")/.."
want=("${@:-dataset pilot pilot2 calib}")
want=(${want[@]})
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

gh release download "$TAG" -R "$REPO" -D "$tmp" -p SHA256SUMS
for name in "${want[@]}"; do
  case "$name" in
    dataset) gh release download "$TAG" -R "$REPO" -D "$tmp" -p 'dataset.tar.part-*' ;;
    pilot|pilot2) gh release download "$TAG" -R "$REPO" -D "$tmp" -p "$name.tar" ;;
    calib) gh release download "$TAG" -R "$REPO" -D "$tmp" -p calib.tar.gz ;;
    *) echo "unknown part: $name (use dataset, pilot, pilot2, calib)" >&2; exit 1 ;;
  esac
done

(cd "$tmp" && grep -F -f <(ls | grep -v SHA256SUMS) SHA256SUMS | shasum -a 256 -c -)

for name in "${want[@]}"; do
  case "$name" in
    dataset) cat "$tmp"/dataset.tar.part-* | tar -xf - ;;
    pilot|pilot2) tar -xf "$tmp/$name.tar" ;;
    calib) tar -xzf "$tmp/calib.tar.gz" ;;
  esac
  echo "restored data/$name"
done
