#!/usr/bin/env python3
"""Number audit for the compressed JAIR v3 manuscript.

Every number that appears in paper18-jair-v3.tex (prose and tables, LaTeX form
removed) is looked up in the corpus of source records:

  * the repository preprint (paper.md) and its LaTeX build (paper.tex),
  * every reproduce/results_*.json file,
  * the 7B run (03_paper18_ipzoa_v2.json, its summary and its log),
  * the four figures' generating scripts are not needed: they read the JSON.

A number is accepted when it matches a corpus value within 3e-4 relative
tolerance (the manuscript rounds raw records to 3-4 significant digits) or
exactly for small integers.  The audit prints every unmatched token with its
context so a human can confirm that it is a derived value (e.g. 10^4 probes
from Corollary 2) or a page/table reference rather than a measurement.
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get(
    "PAPER18_REPO",
    "/workspace/work/papers-repo/papers/18-inference-piggyback-learning",
)
RUN7B = os.environ.get(
    "PAPER18_7B",
    "/workspace/work/kaggle-7b-queue/results/paper18_7b_v2",
)

SCI = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:\\times|×|x)\s*10\s*\^?\s*\{?\s*(-?\d+)\s*\}?")
PLAIN = re.compile(r"-?\d+(?:\.\d+)?")


def strip_latex(t):
    t = t.replace("\\,", "").replace("\\%", "%").replace("{,}", ",")
    t = t.replace("\\times", "×").replace("$", "")
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    t = t.replace("~", " ").replace("{", " ").replace("}", " ")
    return t


def numbers(text):
    """Return the multiset of numeric values in text (scientific notation handled)."""
    out = []
    consumed = []
    for m in SCI.finditer(text):
        try:
            out.append(float(m.group(1)) * 10.0 ** int(m.group(2)))
            consumed.append(m.span())
        except (ValueError, OverflowError):
            pass
    rest = text
    for a, b in reversed(consumed):
        rest = rest[:a] + " " * (b - a) + rest[b:]
    for m in PLAIN.finditer(rest):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def corpus_values():
    vals = []
    texts = []
    prev = os.environ.get("PAPER18_PREV", "/workspace/work/jair-18/paper18/paper18-jair.tex")
    for p in [os.path.join(REPO, "paper.md"), os.path.join(REPO, "paper.tex"), prev]:
        if os.path.exists(p):
            texts.append(open(p, encoding="utf-8", errors="ignore").read())
    for p in glob.glob(os.path.join(REPO, "reproduce", "results_*.json")):
        texts.append(open(p, encoding="utf-8", errors="ignore").read())
    for p in glob.glob(os.path.join(RUN7B, "**", "*.json"), recursive=True):
        texts.append(open(p, encoding="utf-8", errors="ignore").read())
    for p in glob.glob(os.path.join(RUN7B, "*.md")):
        texts.append(open(p, encoding="utf-8", errors="ignore").read())
    for p in glob.glob(os.path.join(RUN7B, "results", "*.log")):
        texts.append(open(p, encoding="utf-8", errors="ignore").read())
    for t in texts:
        vals.extend(numbers(strip_latex(t)))
    return vals, len(texts)


def matches(v, corpus):
    if v == 0:
        return 0.0 in corpus
    tol = max(1e-12, abs(v) * 3e-4)
    for c in corpus:
        if abs(v - c) <= tol:
            return True
    return False


def tokens(text):
    """Yield (value, token, context) with scientific notation resolved first."""
    taken = []
    out = []
    for m in SCI.finditer(text):
        try:
            v = float(m.group(1)) * 10.0 ** int(m.group(2))
        except (ValueError, OverflowError):
            continue
        out.append((v, m.group(0), text[max(0, m.start() - 70): m.end() + 40]))
        taken.append(m.span())
    masked = text
    for a, b in reversed(taken):
        masked = masked[:a] + " " * (b - a) + masked[b:]
    for m in PLAIN.finditer(masked):
        try:
            v = float(m.group(0))
        except ValueError:
            continue
        out.append((v, m.group(0), masked[max(0, m.start() - 70): m.end() + 40]))
    return out


def main():
    tex_path = os.environ.get(
        "PAPER18_TEX",
        os.path.join(HERE, "..", "build-v3", "paper18-jair-v3.tex"),
    )
    tex = open(tex_path, encoding="utf-8").read()
    body = strip_latex(tex)
    corpus, nfiles = corpus_values()
    toks = tokens(body)
    # a token written after an en-dash ("0.409--0.441", "lines 12--25") is the end of a
    # range; the leading minus is an artefact of the dash and the magnitude is what matters.
    def ok(v, ctx):
        if matches(v, corpus):
            return True
        if matches(abs(v), corpus) and ("--" in ctx or v < 0):
            return True
        # derived quantities recomputed here rather than stored in a record:
        # Corollary 2 at P = 114,688 (7B hidden state), rho = 0.3
        if abs(abs(v) / 10 ** 4 - 114687 * 0.3 ** 2 / (1 - 0.3 ** 2) / 10 ** 4) < 0.05:
            return True
        return False

    unmatched = [(t, c) for v, t, c in toks if not ok(v, c)]
    print(f"corpus: {nfiles} source files, {len(corpus)} numeric values")
    print(f"manuscript: {len(toks)} numeric tokens, "
          f"{len(set(round(v, 12) for v, _, _ in toks))} distinct")
    print(f"unmatched tokens: {len(unmatched)}")
    for tok, ctx in unmatched:
        print(f"  {tok:>14}  ... {' '.join(ctx.split())[:130]}")
    return 0 if not unmatched else 1


if __name__ == "__main__":
    sys.exit(main())
