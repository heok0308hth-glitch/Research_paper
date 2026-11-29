#!/usr/bin/env python3
r"""
Page budget of the body.

Until 2026-11-29 this script estimated the page count from a word count at 1,050 words
per page, because there was no TeX installation on the machine.  The first real compile
(tectonic, 17th cycle) showed that coefficient to be 1.5-1.6x optimistic: the body holds
5,000-7,000 words of dense text, equations, theorem environments and floats, i.e. about
600 words per page, and the estimate was replaced by a measurement.

The measurement would rather understate than overstate the body, so it takes the page on
which the appendix begins and counts the body as every page before it, plus that page
itself whenever body text still runs above the appendix heading there (a spill).  The
appendix's first paragraph ("Each experiment is one script that writes one JSON file") is
the marker; the section title alone is not, because the appendix's later headings also
contain the words used in old versions of this script.

  * If downloads/iclr-2028-paper-final.pdf exists, the body's page count is read from it.
  * Otherwise the fallback estimate uses the measured 600 words per page and says so.

The budget is nine pages, the ICLR limit.  Exit code is non-zero when the body is over it.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SECT = os.path.join(HERE, "sections")
TREE = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PDF = os.path.join(TREE, "downloads", "iclr-2028-paper-final.pdf")
WORDS_PER_PAGE_MEASURED = 600.0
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


body = 0
figs = tables = 0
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

pages = None
if os.path.exists(PDF):
    try:
        import pymupdf

        doc = pymupdf.open(PDF)
        start, spill = None, 0
        for i in range(doc.page_count):
            t = doc[i].get_text()
            k = t.find(APPENDIX_MARKER)
            if k >= 0:
                start = i + 1
                spill = 1 if len(t[:k].strip()) >= SPILL_CHARS else 0
                break
        if start:
            pages = start - 1 + spill
            print(f"  compiled: {doc.page_count} pages; the appendix begins on page {start}"
                  f"{' (with body text above it)' if spill else ''}")
        else:
            print(f"  compiled: {doc.page_count} pages, appendix marker not found")
    except Exception as e:                                    # noqa: BLE001
        print(f"  compiled: could not be read ({type(e).__name__})")

if pages is not None:
    print(f"  measured body {pages} pages of {BUDGET}")
    ok = pages <= BUDGET
else:
    est = body / WORDS_PER_PAGE_MEASURED
    print(f"  no usable PDF: estimate {est:.2f} pages of {BUDGET} at the measured "
          f"{WORDS_PER_PAGE_MEASURED:.0f} words per page")
    ok = est <= BUDGET
print("  within the page budget" if ok else
      f"  OVER the page budget: the body is {pages if pages is not None else est:.1f} "
      f"pages against a limit of {BUDGET}")
sys.exit(0 if ok else 1)
