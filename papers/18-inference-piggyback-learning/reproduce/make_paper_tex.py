"""Typeset paper.tex from paper.md.

paper.md is the single source of the text and of every number; this script only
carries the structure across (sections, paragraphs, display equations, tables,
figures, lists, the pseudocode listing and the bibliography), so that the
Markdown and the PDF cannot drift apart.

usage: python make_paper_tex.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MD = os.path.join(ROOT, "paper.md")
OUT = os.path.join(ROOT, "paper.tex")

PRE = os.path.join(HERE, "preamble.tex")
ALGO = os.path.join(HERE, "algorithm.txt")
ALGX = os.path.join(HERE, "algorithm.tex")
BIB = os.path.join(HERE, "references.tex")

TABLE_SPECS = {
    # caption or first header cell -> (column spec, wrap in \resizebox)
    "File": (r"l >{\raggedright\arraybackslash}p{0.62\textwidth}", False),
    "The real-model run": (r">{\raggedright\arraybackslash}p{2.9cm} "
                           r">{\raggedright\arraybackslash}p{0.62\textwidth}", False),
    "The strengthening runs": (r">{\raggedright\arraybackslash}p{2.6cm} "
                               r">{\raggedright\arraybackslash}p{0.64\textwidth}", False),
    "Table 22. Difference from the closest prior work": (
        r">{\raggedright\arraybackslash}p{2.9cm} "
        r">{\raggedright\arraybackslash}p{1.7cm} "
        r">{\raggedright\arraybackslash}p{1.6cm} "
        r">{\centering\arraybackslash}p{1.45cm} "
        r">{\centering\arraybackslash}p{1.1cm} "
        r">{\centering\arraybackslash}p{1.55cm} "
        r">{\raggedright\arraybackslash}p{1.8cm}", False),
}

UNI = [
    ("\u00d7", r"$\times$"),          # multiplication sign
    ("\u2192", r"$\to$"),             # right arrow
    ("\u00b1", r"$\pm$"),
    ("\u00b0C", r"$^\circ$C"),
    ("\u00b5s", r"$\mu$s"),
    ("\u00b5", r"$\mu$"),
    ("\u2248", r"$\approx$"),
    ("\u2265", r"$\ge$"),
    ("\u2264", r"$\le$"),
    ("\u2013", "--"),
    ("\u2014", "---"),
    ("\u2018", "`"),
    ("\u2019", "'"),
    ("\u201c", "``"),
    ("\u201d", "''"),
    ("\u2190", r"$\leftarrow$"),
    ("\u2191", r"$\uparrow$"),
    ("\u2193", r"$\downarrow$"),
    ("\u25b7", r"$\triangleright$"),
    ("\u03b5", r"$\epsilon$"),
    ("\u03c1", r"$\rho$"),
    ("\u03b4", r"$\delta$"),
    ("\u03b2", r"$\beta$"),
    ("\u03b3", r"$\gamma$"),
    ("\u03c3", r"$\sigma$"),
    ("\u03bd", r"$\nu$"),
    ("\u03a3", r"$\Sigma$"),
    ("\u0394", r"$\Delta$"),
    ("\u2113", r"$\ell$"),
    ("\u011d", r"$\hat{g}$"),
    ("\u2208", r"$\in$"),
    ("\u2016", r"$\|$"),
    ("\u2308", r"$\lceil$"),
    ("\u2309", r"$\rceil$"),
    ("\u27e8", r"$\langle$"),
    ("\u27e9", r"$\rangle$"),
    ("\u221e", r"$\infty$"),
    ("\u2212", r"$-$"),
    ("\u00b7", r"$\cdot$"),
    ("\u2080", r"$_0$"),
    ("\u00e9", r"\'e"),
    ("\u00e4", r'\"a'),
    ("\u00fc", r'\"u'),
    ("\u2713", r"$\checkmark$"),
    ("\u2717", r"$\times$"),
    ("\u25b3", r"$\triangle$"),
    ("\u2026", r"\ldots{}"),
    ("\u00a0", " "),
]


URL_RE = re.compile(r"https?://[^\s)\]]*[^\s).,;:\]]")
_URLS = []


def _stash_url(m):
    """Keep a bare URL out of the escaping pass; it is emitted as a url command."""
    _URLS.append(m.group(0))
    return "\x01%d\x01" % (len(_URLS) - 1)


def esc(s):
    """Escape plain (non-math) text."""
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("^", r"\textasciicircum{}"),
                 ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    for a, b in UNI:
        s = s.replace(a, b)
    return s


def smart_quotes(s):
    out, open_q = [], True
    for ch in s:
        if ch == '"':
            out.append("``" if open_q else "''")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


_SPANS = []


def inline(s, _top=True):
    """Convert inline markdown (code, quotes, bold, italic, math) to LaTeX."""
    global _SPANS, _URLS
    if _top:
        _SPANS = []
        _URLS = []
    s = URL_RE.sub(_stash_url, s)

    def stash(m):
        _SPANS.append(m.group(1))
        return "\x00%d\x00" % (len(_SPANS) - 1)

    s = re.sub(r"`([^`]+)`", stash, s)
    s = smart_quotes(s)
    out, i = [], 0
    while i < len(s):
        if s.startswith("**", i):
            j = s.find("**", i + 2)
            if j > 0:
                out.append(r"\textbf{" + inline(s[i + 2:j], False) + "}")
                i = j + 2
                continue
        if s[i] == "*" and not s.startswith("**", i):
            j = s.find("*", i + 1)
            if j > 0 and not s.startswith("**", j):
                out.append(r"\emph{" + inline(s[i + 1:j], False) + "}")
                i = j + 1
                continue
        if s[i] == "$":
            j = s.find("$", i + 1)
            if j > 0:
                out.append("$" + s[i + 1:j] + "$")
                i = j + 1
                continue
        j = i
        while j < len(s) and s[j] not in "*$":
            j += 1
        if j == i:
            j = i + 1
        out.append(esc(s[i:j]))
        i = j
    res = "".join(out)
    if _top:
        res = re.sub(r"\x00(\d+)\x00",
                     lambda m: r"\texttt{" + esc(_SPANS[int(m.group(1))]) + "}", res)
    res = re.sub(r"\x01(\d+)\x01",
                 lambda m: r"\url{" + _URLS[int(m.group(1))] + "}", res)
    return res


def cells(row):
    """Split a pipe row outside math mode."""
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    out, cur, math = [], [], False
    for ch in row:
        if ch == "$":
            math = not math
        if ch == "|" and not math:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [c.strip() for c in out]


def emit_table(lines, i):
    """Table starting at lines[i]; returns (latex, next index)."""
    caption = None
    if lines[i].lstrip().startswith("**") and lines[i].rstrip().endswith("**"):
        caption = lines[i].strip()[2:-2]
        i += 1
        while i < len(lines) and not lines[i].strip():
            i += 1
    rows = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append(lines[i])
        i += 1
    if not rows:
        raise SystemExit('empty table at line %d: %r' % (i + 1, lines[i][:80]))
    header, body = rows[0], rows[2:]
    cols = cells(header)
    n = len(cols)
    def cell(c):
        return inline(c).replace("/", "/\\allowbreak{}")

    rew = [cell(c) for c in cols]
    bodyrew = [[cell(c) for c in cells(r)] for r in body]
    width = max(len(r) for r in [header] + body)
    spec = "l" + "c" * (n - 1)
    key = caption or cols[0]
    over = None
    for k, v in TABLE_SPECS.items():
        if key.startswith(k):
            over = v
            break
    if over:
        spec, shrink = over
    else:
        shrink = n >= 7 or width > 95
    out = []
    out.append(r"\begin{table}[!htbp]")
    out.append(r"\centering")
    if caption:
        out.append(r"\begin{minipage}{0.94\textwidth}")
        out.append(r"\small\textbf{" + inline(caption) + r"}")
        out.append(r"\end{minipage}\par\vspace{3pt}")
    out.append(r"\begin{minipage}{0.94\textwidth}")
    out.append(r"\centering")
    out.append(r"\footnotesize" if shrink else r"\small")
    if shrink:
        out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{" + spec + "}")
    out.append(r"\toprule")
    for idx in range(len(bodyrew)):
        if idx == 0:
            out.append(" & ".join(rew) + r" \\")
            out.append(r"\midrule")
        out.append(" & ".join(bodyrew[idx]) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    if shrink:
        out.append(r"}")
    out.append(r"\end{minipage}")
    out.append(r"\end{table}")
    return "\n".join(out), i


def emit_figure(lines, i):
    m = re.match(r"!\[(.*?)\]\((.*?)\)", lines[i].strip())
    alt, path = m.group(1), m.group(2)
    j = i + 1
    cap = ""
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j < len(lines) and lines[j].strip().startswith("*"):
        cap = lines[j].strip().strip("*")
        j += 1
    out = [
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\includegraphics[width=\textwidth]{" + path + "}",
        r"\par\vspace{8pt}",
        r"\begin{minipage}{0.94\textwidth}",
        r"\small\textit{" + inline(cap) + r"}",
        r"\end{minipage}",
        r"\end{figure}",
    ]
    return "\n".join(out), j


def main():
    lines = open(MD).read().split("\n")
    pre = open(PRE).read()
    algo = open(ALGO).read().rstrip("\n")
    algx = open(ALGX).read().rstrip("\n")
    bib = open(BIB).read()

    out = [pre]
    eqno = [0]
    appx = [False]
    i = 0
    in_abstract = False
    para = []

    def flush():
        if para:
            joined = " ".join(para)
            if joined.startswith(("Code layout", "The strengthening runs")):
                # paragraphs whose text is mostly \texttt tokens break badly when justified
                out.append("{\\raggedright " + inline(joined) + "\\par}")
            else:
                out.append(inline(joined))
            out.append("")
            para.clear()

    while i < len(lines):
        line = lines[i]
        st = line.strip()

        if st.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            i += 1
            is_algo = bool(block and block[0].startswith("Algorithm 1"))
            if is_algo:
                # typeset as a real algorithm float (algorithmic), from algorithm.tex
                out.append(algx)
                out.append("")
                continue
            body = "\n".join(block)
            if False:
                pass
            else:
                out.append(r"\noindent\begin{minipage}{\linewidth}")
            out.append(r"\begin{lstlisting}[language={},basicstyle=\ttfamily\scriptsize,"
                       r"breaklines=true,columns=fullflexible,keepspaces=true,"
                       r"frame=leftline,xleftmargin=6pt,aboveskip=6pt,belowskip=6pt]")
            out.append(body)
            out.append(r"\end{lstlisting}")
            if is_algo:
                out.append(r"\end{minipage}")
                out.append(r"\end{table}")
            else:
                out.append(r"\end{minipage}")
            out.append("")
            continue

        if st == "---":
            flush()
            i += 1
            continue

        if st.startswith("# "):
            i += 1
            continue

        if st.startswith("## "):
            flush()
            title = st[3:].strip()
            if title.startswith("One ordinary inference"):
                i += 1
                continue
            if title == "Abstract":
                out.append(r"\begin{abstract}")
                in_abstract = True
                i += 1
                continue
            if title == "References":
                # flush every pending float before the bibliography, so appendix
                # tables cannot drift into the reference pages
                out.append(r"\clearpage")
                out.append(bib)
                out.append(r"\end{document}")
                open(OUT, "w").write("\n".join(out) + "\n")
                print("wrote", OUT, len(out), "blocks (stopped at References)")
                return
            m = re.match(r"^(\d+)\.\s+(.*)$", title)
            if m:
                out.append(r"\section{" + inline(m.group(2)) + "}")
            elif title.startswith("Appendix"):
                if not appx[0]:
                    out.append(r"\clearpage")
                    appx[0] = True
                m2 = re.match(r"^Appendix ([A-Z])\.\s+(.*)$", title)
                if m2:
                    out.append(r"\section*{Appendix " + m2.group(1) + ". " + inline(m2.group(2)) + "}")
                else:
                    out.append(r"\section*{" + inline(title) + "}")
            else:
                out.append(r"\section*{" + inline(title) + "}")
            i += 1
            continue

        if st.startswith("### "):
            flush()
            title = st[4:].strip()
            m = re.match(r"^(\d+\.\d+)\s+(.*)$", title)
            out.append(r"\subsection{" + inline(m.group(2) if m else title) + "}")
            i += 1
            continue

        if st.startswith("#### "):
            flush()
            out.append(r"\paragraph{" + inline(st[5:].strip()) + "}")
            i += 1
            continue

        if in_abstract and st == "":
            # abstract ends at its closing rule
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and lines[nxt].strip() == "---":
                flush()
                out.append(r"\end{abstract}")
                in_abstract = False
                i = nxt + 1
                continue

        if st.startswith("!["):
            flush()
            tex, i = emit_figure(lines, i)
            out.append(tex)
            out.append("")
            continue

        if st.startswith("**") and st.endswith("**"):
            nxt = i + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and lines[nxt].strip().startswith("|"):
                flush()
                tex, i = emit_table(lines, i)
                out.append(tex)
                out.append("")
                continue

        if st.startswith("|"):
            flush()
            tex, i = emit_table(lines, i)
            out.append(tex)
            out.append("")
            continue

        if st.startswith("> "):
            flush()
            out.append(r"\begin{quote}")
            out.append(inline(st[2:]))
            out.append(r"\end{quote}")
            i += 1
            continue

        if st.startswith("- "):
            flush()
            out.append(r"\begin{itemize}")
            while i < len(lines) and lines[i].strip().startswith("- "):
                indent = len(lines[i]) - len(lines[i].lstrip())
                item = [lines[i].strip()[2:]]
                i += 1
                sub = []
                while i < len(lines) and lines[i].strip():
                    nxt = lines[i]
                    nindent = len(nxt) - len(nxt.lstrip())
                    if nxt.strip().startswith("- ") and nindent > indent:
                        sub.append(nxt.strip()[2:])
                        i += 1
                        continue
                    if nxt.strip().startswith("- ") or re.match(r"^(\d+\. |#|\||!\[|> |\*\*Table)", nxt.strip()):
                        break
                    if nindent > indent and sub:
                        sub[-1] += " " + nxt.strip()
                        i += 1
                        continue
                    item.append(nxt.strip())
                    i += 1
                out.append(r"\item " + inline(" ".join(item)))
                if sub:
                    out.append(r"\begin{itemize}")
                    for sb in sub:
                        out.append(r"\item " + inline(sb))
                    out.append(r"\end{itemize}")
            out.append(r"\end{itemize}")
            continue

        if re.match(r"^\d+\.\s", st):
            flush()
            out.append(r"\begin{enumerate}")
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                item = [re.sub(r"^\d+\.\s+", "", lines[i].strip())]
                i += 1
                while (i < len(lines) and lines[i].strip()
                       and not re.match(r"^(- |\d+\. |#|\||!\[|> |\*\*Table)", lines[i].strip())):
                    item.append(lines[i].strip())
                    i += 1
                out.append(r"\item " + inline(" ".join(item)))
            out.append(r"\end{enumerate}")
            continue

        if st.startswith("$$"):
            flush()
            body = [st[2:].strip()] if st != "$$" else []
            j = i + 1
            while j < len(lines) and not lines[j].strip().endswith("$$"):
                body.append(lines[j].strip())
                j += 1
            if j < len(lines):
                tail = lines[j].strip()
                if tail != "$$":
                    body.append(tail[:-2].strip())
            body = [b for b in body if b]
            joined = "\n".join(body)
            m = re.search(r"\s*,?\s*\\tag\{(\d+)\}", joined)
            if m:
                eqno[0] += 1
                if int(m.group(1)) != eqno[0]:
                    raise SystemExit("equation tag %s out of order (expected %d)"
                                     % (m.group(1), eqno[0]))
                joined = re.sub(r",?\s*\\tag\{\d+\}", "", joined)
            out.append(r"\begin{equation}")
            out.append(joined)
            out.append(r"\end{equation}")
            i = j + 1
            continue

        if st.startswith("**Author:") or st.startswith("**저자"):
            i += 1
            continue

        if not st:
            flush()
            i += 1
            continue

        para.append(st)
        i += 1

    flush()
    out.append(r"\end{document}")
    open(OUT, "w").write("\n".join(out) + "\n")
    print("wrote", OUT, len(out), "blocks")


if __name__ == "__main__":
    main()
