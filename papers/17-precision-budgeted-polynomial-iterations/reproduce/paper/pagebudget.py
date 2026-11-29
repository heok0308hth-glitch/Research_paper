#!/usr/bin/env python3
r"""
Page budget of the body, measured in the official ICLR style.

Until 2026-11-29 this script estimated the page count from a word count, because there
was no TeX installation on the machine.  The compile then showed the coefficient to be
optimistic: the body holds dense text, equations, theorem environments and floats.

Since 2026-11-29 the paper is set in the official ICLR conference style (style/, vendored
unmodified), where the body is one column of 5.5 in by 9 in at 10 pt.  The ICLR limit is
nine pages of main text; references and the appendix may follow.  The measurement is
therefore taken from the compiled PDF, never from a word count:

  * the body is every page before the page on which the appendix's first paragraph
    begins, plus that page itself when body text still runs above the appendix heading
    there (a spill, which counts as a page of body);
  * the appendix's first paragraph ("Each experiment is one script") is the marker: the
    section title alone is not, because later appendix headings share wording;
  * main.tex breaks the page before \appendix, so a compliant body ends on page 9 and
    the appendix begins on page 10.

The compiled PDF is downloads/iclr-2028-paper-final.pdf, which make_standalone.py plus
tectonic produce.  Without it the script says so and exits non-zero rather than guessing.

Exit code is non-zero when the body is over the nine-page budget or cannot be measured.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SECT = os.path.join(HERE, "sections")
TREE = os.path.normpath(os.path.join(HERE, ".."))
DOWNLOADS = os.path.normpath(os.path.join(TREE, "..", "..", "downloads"))
# working tree: the review copy lives in downloads/; packaged archive: make_standalone.py
# writes the standalone file beside these sources, so the compile lands there.
CANDIDATES = [os.path.join(DOWNLOADS, "iclr-2028-paper-final.pdf"),
              os.path.join(HERE, "iclr-2028-paper-final.pdf")]
BUDGET = 9
APPENDIX_MARKER = "Each experiment is one script"
SPILL_CHARS = 200          # body text on the appendix's page that counts as a spill


def words(path):
    s = open(path, encoding="utf-8").read()
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", s)
    s = re.sub(r"[{}$&\\]", " ", s)
    return len([w for w in s.split() if any(c.isalpha() for c in w)])


body = figs = tables = 0
for f in sorted(os.listdir(SECT)):
    if not f.endswith(".tex") or f.startswith("99"):
        continue
    p = os.path.join(SECT, f)
    v = words(p)
    body += v
    s = open(p, encoding="utf-8").read()
    nf = len(re.findall(r"\\begin\{figure\}", s))
    nt = len(re.findall(r"\\begin\{table\}", s))
    figs += nf
    tables += nt
    print(f"  {f:28s} {v:5d} words  figures {nf}  tables {nt}")

print(f"\n  body words {body}  ({figs} figures, {tables} tables)")

PDF = next((p for p in CANDIDATES if os.path.exists(p)), None)
if PDF is None:
    print("  no compiled PDF (looked for:\n    " + "\n    ".join(CANDIDATES) +
          "):\n  run make_standalone.py and tectonic first")
    sys.exit(1)

try:
    import pymupdf
except ImportError:                                          # noqa: BLE001
    import fitz as pymupdf

doc = pymupdf.open(PDF)
start = spill = None
for i in range(doc.page_count):
    t = doc[i].get_text()
    k = t.find(APPENDIX_MARKER)
    if k >= 0:
        start = i + 1
        spill = 1 if len(t[:k].strip()) >= SPILL_CHARS else 0
        break
if start is None:
    print(f"  compiled: {doc.page_count} pages, appendix marker not found")
    sys.exit(1)

pages = start - 1 + spill
print(f"  compiled: {doc.page_count} pages; the appendix begins on page {start}"
      f"{' (with body text above it)' if spill else ' (at the top of the page)'}")
print(f"  measured body {pages} pages of {BUDGET}")
ok = pages <= BUDGET
print("  within the page budget" if ok else
      f"  OVER the page budget: the body is {pages} pages against a limit of {BUDGET}")
sys.exit(0 if ok else 1)
