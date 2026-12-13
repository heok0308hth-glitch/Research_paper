#!/bin/sh
# Regenerate MANIFEST.sha256 (everything but paper/ and the two manifests) and
# MANIFEST-paper.sha256 (the manuscript sources).
#
# Usage:  ./make_manifest.sh
set -eu
cd "$(dirname "$0")"

find . -type f \
    ! -name 'MANIFEST.sha256' ! -name 'MANIFEST-paper.sha256' \
    ! -path './paper/*' ! -path './.git/*' ! -name '*.pyc' ! -path '*/__pycache__/*' \
  | sed 's|^\./||' | LC_ALL=C sort | xargs -d '\n' sha256sum > MANIFEST.sha256

find paper -type f ! -name '*.pyc' ! -path '*__pycache__*' \
  | LC_ALL=C sort | xargs -d '\n' sha256sum > MANIFEST-paper.sha256

echo "MANIFEST.sha256: $(wc -l < MANIFEST.sha256) entries"
echo "MANIFEST-paper.sha256: $(wc -l < MANIFEST-paper.sha256) entries"
