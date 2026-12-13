#!/usr/bin/env python3
"""Text QA for the TMLR sources: spelling, typography, and phrasing that reads as
machine-written rather than as a numerical-linear-algebra author.

  python3 qa_text.py                  # full report
  python3 qa_text.py --spell          # unknown words only
  python3 qa_text.py --tone           # phrasing counts only

Spelling is checked with pyspellchecker over the prose of sections/*.tex and
main.tex.  Mathematics, table bodies, labels, citation keys and macro arguments
that are not prose are removed first, so the remaining tokens are English words.
Words the project uses as terms (pilot names, file names, `Newton-Schulz',
`fp8', ...) live in qa_allow.txt and are not reported.
"""
import glob
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOW = os.path.join(HERE, "qa_allow.txt")

# Phrases that show up in machine-written ML prose far more often than in a
# numerical-analysis paper.  Each is counted and located.
TONE = [
    "delve", "crucial", "crucially", "underscore", "underscores", "underscoring",
    "landscape", "comprehensive", "comprehensively", "notably", "notable",
    "moreover", "furthermore", "it is worth noting", "worth noting", "importantly",
    "pivotal", "seamless", "seamlessly", "leverage", "leveraging", "intricate",
    "realm", "testament", "meticulous", "meticulously", "tapestry", "interplay",
    "myriad", "shed light", "pave the way", "novel framework", "groundbreaking",
    "cutting-edge", "state-of-the-art", "in summary", "in conclusion",
    "plays a vital role", "plays a key role", "a wide range of", "in the realm of",
    "to this end", "overall,", "indeed,", "of paramount", "paramount",
    "unprecedented", "profound", "holistic", "robust and", "rich", "vibrant",
    "nuanced", "multifaceted", "in essence", "in today's", "ever-evolving",
    "game-changer", "deep dive", "drill down", "unpack", "harness",
]

MATH_ENVS = ["equation", "equation*", "align", "align*", "gather", "gather*",
             "eqnarray", "eqnarray*", "displaymath", "math"]


def strip_tex(s):
    s = re.sub(r"(?<!\\)%.*", "", s)                       # comments
    for env in MATH_ENVS:
        s = re.sub(r"\\begin\{%s\}.*?\\end\{%s\}" % (re.escape(env), re.escape(env)),
                   " ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " ", s, flags=re.S)
    s = re.sub(r"\$\$.*?\$\$", " ", s, flags=re.S)
    s = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{(tabular|tabular\*|array)\}.*?\\end\{\1\}", " ", s, flags=re.S)
    # commands: keep the argument of the text-carrying ones, drop the rest
    s = re.sub(r"\\(cite[a-z]*|ref|eqref|label|input|include|bibliography|"
               r"includegraphics|url|href|texttt|verb|begin|end|vspace|hspace|"
               r"setlength|rule|hfill|vfill|noindent|small|footnotesize|centering|"
               r"toprule|midrule|bottomrule|item|dagger)(\[[^\]]*\])?\{[^{}]*\}", " ", s)
    s = re.sub(r"\\(emph|textit|textbf|textsc|mathrm|mathbf|operatorname|"
               r"section|subsection|paragraph|caption|title|footnote)\*?\{", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)     # any remaining command
    s = s.replace("{", " ").replace("}", " ").replace("\\", " ")
    s = s.replace("~", " ").replace("&", " ")
    return s


def words_of(text):
    return re.findall(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]", text)


def load_allow():
    if not os.path.exists(ALLOW):
        return set()
    out = set()
    for line in open(ALLOW, encoding="utf-8"):
        line = line.split("#")[0].strip()
        if line:
            out.add(line.lower())
    return out


def mechanical(files, per_file, prose):
    """Checks that are reliable: the rendered PDF for doubled words and unresolved
    markers, and the sources for label/ref consistency and non-ASCII characters."""
    print("=== mechanical checks")
    issues = 0
    pdf = os.path.join(HERE, "out", "main.pdf")
    if os.path.exists(pdf):
        import pymupdf
        doc = pymupdf.open(pdf)
        for pno, page in enumerate(doc, start=1):
            t = page.get_text()
            for m in re.finditer(r"\b(\w{2,})\s+\1\b", t, re.I):
                if m.group(1).lower() in ("the", "a", "of", "and", "to", "in", "is"):
                    print("  dup word  p%-3d %s" % (pno, m.group(0)))
                    issues += 1
            for tok in ("??", "[?]"):
                if tok in t:
                    print("  unresolved %s on p%d" % (tok, pno))
                    issues += 1
        print("  pdf: %d pages scanned for doubled words and '??'" % doc.page_count)
    else:
        print("  no out/main.pdf yet: build first for the rendered-text checks")
    for f in files:
        raw = open(f, encoding="utf-8").read()
        body = re.sub(r"(?<!\\)%.*", "", raw)
        for m in re.finditer(r"[A-Za-z]\s+[,.;](?!\d)", body):
            print("  space before punct  %-22s %r" % (os.path.basename(f), m.group(0)))
            issues += 1
        if raw.count("{") != raw.count("}"):
            print("  unbalanced braces  %s (%d vs %d)" % (os.path.basename(f), raw.count("{"), raw.count("}")))
            issues += 1
        bad = set(re.findall(r"[^\x00-\x7f]", raw))
        if bad:
            print("  non-ascii          %s %r" % (os.path.basename(f), ".".join(sorted(bad))))
    # reference / label consistency
    labels, refs = set(), []
    for f in files:
        raw = open(f, encoding="utf-8").read()
        labels |= set(re.findall(r"\\label\{([^}]*)\}", raw))
        refs += [(os.path.basename(f), r) for r in re.findall(r"\\(?:eq)?ref\{([^}]*)\}", raw)]
    missing = [(fn, r) for fn, r in refs if r not in labels]
    for fn, r in missing:
        print("  ref without label  %-22s %s" % (fn, r))
    print("  labels %d, refs %d, unresolved %d" % (len(labels), len(refs), len(missing)))
    print("  mechanical issues: %d" % (issues + len(missing)))
    return issues + len(missing)


def main():
    only_spell = "--spell" in sys.argv
    only_tone = "--tone" in sys.argv
    files = sorted(glob.glob(os.path.join(HERE, "sections", "*.tex"))) + \
        [os.path.join(HERE, "main.tex")]
    allow = load_allow()

    prose, per_file = [], {}
    for f in files:
        t = strip_tex(open(f, encoding="utf-8").read())
        per_file[os.path.basename(f)] = t
        prose.append(t)
    prose = "\n".join(prose)

    if not only_tone:
        mechanical(files, per_file, prose)
        print()
        try:
            from spellchecker import SpellChecker
        except ImportError:
            print("pyspellchecker not installed: pip install pyspellchecker")
            return 2
        sp = SpellChecker(distance=1)
        cnt = Counter(w.strip("-'").lower() for w in words_of(prose))
        cnt.pop("", None)
        unknown = {w: n for w, n in cnt.items()
                   if w not in allow and w.isalpha() and len(w) > 1}
        bad = sp.unknown(list(unknown))
        rows = []
        for w in sorted(bad):
            where = [fn for fn, t in per_file.items()
                     if re.search(r"\b%s\b" % re.escape(w), t, re.I)]
            rows.append((unknown[w], w, ",".join(where)))
        rows.sort(reverse=True)
        print("=== spelling: %d unknown tokens (allow-list %d entries)"
              % (len(rows), len(allow)))
        for n, w, where in rows:
            print("%5d  %-24s %s" % (n, w, where[:90]))

    if not only_spell:
        print("\n=== phrasing counts (suspicious / total words)")
        total = len(words_of(prose))
        low = prose.lower()
        flagged = 0
        for phrase in TONE:
            n = len(re.findall(r"\b%s" % re.escape(phrase), low))
            if n:
                flagged += n
                where = [fn for fn, t in per_file.items()
                         if re.search(r"\b%s" % re.escape(phrase), t.lower())]
                print("%4d  %-28s %s" % (n, phrase, ",".join(where)[:70]))
        print("total flagged %d in %d words (%.2f per 1000)" % (flagged, total, 1000.0 * flagged / max(total, 1)))
        # three-item lists joined by commas inside one sentence: a machine habit
        tri = re.findall(r"\b\w+, \w+,? and \w+\b", prose)
        print("\n=== comma triples (a, b and c): %d occurrences" % len(tri))
        for t in tri[:20]:
            print("   ", t)
        # sentence lengths, for rhythm
        sents = [s for s in re.split(r"(?<=[.!?])\s+", prose) if len(s.split()) > 2]
        lens = [len(s.split()) for s in sents]
        if lens:
            lens.sort()
            print("\n=== sentences: %d, median %d words, longest %d" % (
                len(lens), lens[len(lens) // 2], lens[-1]))
            print("    short (<8 words): %d (%.0f%%)" % (
                sum(1 for x in lens if x < 8), 100.0 * sum(1 for x in lens if x < 8) / len(lens)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
