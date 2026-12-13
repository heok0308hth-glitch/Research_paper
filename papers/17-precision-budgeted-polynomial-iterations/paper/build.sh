#!/bin/sh
# Build the preprint (TMLR style, preprint option: author named, no review header).
# Needs tectonic (https://tectonic-typesetting.github.io). Every number in the text is
# checked against the results JSON by verify_numbers.py.
set -e
cd "$(dirname "$0")"
TECTONIC=${TECTONIC:-tectonic}
"$TECTONIC" -X compile main.tex --outdir . --keep-logs 2>&1 | grep -E "^error" || true
python3 - main.log <<'PY'
import re, sys, pymupdf
log = open(sys.argv[1], encoding='utf-8', errors='replace').read()
over = len(re.findall(r'Overfull \\[hv]box', log))
d = pymupdf.open('main.pdf')
body = None
for i, page in enumerate(d, start=1):
    for b in page.get_text('blocks'):
        if b[4].startswith('References'):
            body = (i - 1) + max(0.0, (b[1] - 82.0) / 648.0)
            break
    if body is not None:
        break
print('overfull %d, %d pages, body ends at %.2f pages' % (over, d.page_count, body))
print('title  : %s' % d.metadata.get('title', ''))
print('author : %s' % d.metadata.get('author', ''))
PY
echo "built main.pdf"
