#!/usr/bin/env bash
# Build the TMLR manuscript and run the checks P1 has to pass:
#   1  compile with the vendored tectonic binary, no error, no overfull box
#   2  the body (sections 1-9 + Broader impact) ends on page 12 or earlier
#   3  the PDF and the sources carry no author identity and no absolute path
#   4  no unresolved reference or citation
#
# Usage:  ./build.sh            compile, then check
#         ./build.sh --check    check the existing out/main.pdf
set -u
cd "$(dirname "$0")"
if [ -z "${TECTONIC:-}" ]; then
  if command -v tectonic >/dev/null 2>&1; then TECTONIC=$(command -v tectonic)
  else TECTONIC=../../../.tools/tectonic; fi
fi
LOG=out/main.log

if [ "${1:-}" != "--check" ]; then
  mkdir -p out
  "$TECTONIC" -X compile main.tex --outdir out --keep-logs 2>&1 | grep -E "^(error|warning: .*Overfull)" && echo "COMPILE: error above"
fi

python3 - "$LOG" <<'PY'
import re, sys, glob, os
import pymupdf

log = sys.argv[1]
text = open(log, encoding='utf-8', errors='replace').read() if os.path.exists(log) else ''
fail = []

over = len(re.findall(r'Overfull \\[hv]box', text))
undef = re.findall(r'(Reference|Citation) `[^\']+\' on page \d+ undefined', text)
pdf = pymupdf.open('out/main.pdf')
body = None
for i, page in enumerate(pdf, start=1):
    for b in page.get_text('blocks'):
        if b[4].startswith('References'):
            # first body line of a page sits at y=82..86; text column is 648pt tall
            body = (i - 1) + max(0.0, (b[1] - 82.0) / 648.0)
            break
    if body is not None:
        break

print('compile : overfull %d, undefined %d' % (over, len(undef)))
print('pages   : %d total, body ends at %.2f pages (References %s)'
      % (pdf.page_count, body, 'page %d' % (int(body) + 1)))
print('title   : %s' % pdf.metadata.get('title', ''))

full = ''.join(p.get_text() for p in pdf)
src = ''
for pat in ('main.tex', 'sections/*.tex', 'references.bib', 'figures/*.tex'):
    for f in glob.glob(pat):
        src += open(f, encoding='utf-8').read()
# The remaining anonymity patterns -- the author's name, e-mail and handle, absolute paths of
# the working copy, and venue abbreviations -- are read from .anon_patterns beside this script
# when that file exists.  The file is kept out of the distributed copy of these sources, so that
# the strings it searches for do not appear in them; the scan of the anonymous block below runs
# in either case.
pats = {
    'anonymous block missing': r'^(?![\s\S]*Anonymous authors)',
}
_pf = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), '.anon_patterns')
if os.path.exists(_pf):
    for line in open(_pf, encoding='utf-8'):
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            pats[k.strip()] = v.strip()
for _k in list(pats):
    if pats[_k] == '':
        del pats[_k]
print('--- anonymity scan (PDF / sources)')
for name, pat in pats.items():
    n_pdf = len(re.findall(pat, full))
    n_src = len(re.findall(pat, src))
    flag = 'ok' if (n_pdf == 0 and (n_src == 0 or name == 'anonymous block missing')) else 'CHECK'
    print('%-24s pdf %d  src %d  %s' % (name, n_pdf, n_src, flag))
    if name != 'anonymous block missing' and (n_pdf or n_src):
        fail.append(name)

if over:
    fail.append('overfull')
if undef:
    fail.append('undefined ref')
if body is None or body > 12.02:
    fail.append('body over 12 pages')
if 'Anonymous authors' not in full:
    fail.append('anonymous block')

print('RESULT  : %s' % ('PASS' if not fail else 'FAIL ' + ', '.join(fail)))
sys.exit(1 if fail else 0)
PY
