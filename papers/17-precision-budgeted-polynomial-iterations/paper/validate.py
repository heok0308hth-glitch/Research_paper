#!/usr/bin/env python3
r"""
Static validation of the paper sources (no TeX installation is available).

Checks
  1. environment balance (begin/end, nested)
  2. brace balance and $ parity per file
  3. every \ref, \eqref, \autoref target is a defined \label
  4. no duplicate \label
  5. every \cite key exists in references.bib
  6. every table has a caption and a label
  7. table rows have as many cells as the column spec declares
  8. no vendor fingerprint or machine-written stock phrase in the text
  9. word count of the body
Exit code is non-zero if any check fails.
r"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SECT = os.path.join(HERE, "sections")
MAIN = os.path.join(HERE, "main.tex")
BIB = os.path.join(HERE, "references.bib")

fails = []
warns = []


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


files = [MAIN] + [os.path.join(SECT, f) for f in sorted(os.listdir(SECT)) if f.endswith(".tex")]
texts = {p: read(p) for p in files}


def strip_comments(s):
    return re.sub(r"(?<!\\)%.*", "", s)


# ---------------------------------------------------------------- 1. environments
def check_envs(path, s):
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            stack.append((name, m.start()))
        else:
            if not stack:
                fails.append(f"{os.path.basename(path)}: \\end{{{name}}} without \\begin")
            elif stack[-1][0] != name:
                fails.append(f"{os.path.basename(path)}: \\end{{{name}}} closes \\begin{{{stack[-1][0]}}}")
                stack.pop()
            else:
                stack.pop()
    for name, pos in stack:
        line = s[:pos].count("\n") + 1
        fails.append(f"{os.path.basename(path)}:{line}: unclosed \\begin{{{name}}}")


# ---------------------------------------------------------------- 2. braces and $
def check_braces(path, s):
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                line = s[:i].count("\n") + 1
                fails.append(f"{os.path.basename(path)}:{line}: unbalanced closing brace")
                depth = 0
        i += 1
    if depth:
        fails.append(f"{os.path.basename(path)}: {depth} unclosed brace(s)")


def check_dollars(path, s):
    t = re.sub(r"\\\$", "", s)
    t = re.sub(r"\\\[.*?\\\]", "", t, flags=re.S)
    if t.count("$") % 2:
        fails.append(f"{os.path.basename(path)}: odd number of $ delimiters ({t.count('$')})")


# ---------------------------------------------------------------- 3-4. labels
labels = {}
for p, s in texts.items():
    for m in re.finditer(r"\\label\{([^}]+)\}", s):
        key = m.group(1)
        if key in labels:
            fails.append(f"duplicate label {key} in {os.path.basename(p)} and {os.path.basename(labels[key])}")
        labels[key] = p

for p, s in texts.items():
    for pat in (r"\\ref\{([^}]+)\}", r"\\eqref\{([^}]+)\}", r"\\autoref\{([^}]+)\}"):
        for m in re.finditer(pat, s):
            if m.group(1) not in labels:
                fails.append(f"{os.path.basename(p)}: undefined reference {m.group(1)}")

# ---------------------------------------------------------------- 5. citations
bib = read(BIB)
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for p, s in texts.items():
    for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", s):
        for k in m.group(1).split(","):
            cited.add(k.strip())
for k in sorted(cited):
    if k not in bibkeys:
        fails.append(f"citation key not in references.bib: {k}")
for k in sorted(bibkeys - cited):
    warns.append(f"bib entry never cited: {k}")

# ---------------------------------------------------------------- 6-7. tables
def col_count(spec):
    spec = spec.strip()
    n = 0
    i = 0
    while i < len(spec):
        c = spec[i]
        if c == "{":
            # skip the argument of a column modifier such as >{\raggedright} or @{..}
            depth = 0
            while i < len(spec):
                if spec[i] == "{":
                    depth += 1
                elif spec[i] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
        elif c in "clrX":
            n += 1
        elif c in "pmb" and i + 1 < len(spec) and spec[i + 1] == "{":
            n += 1
        elif c in "|@!><":
            pass
        i += 1
    return n


def split_top(s, sep):
    """Split on `sep` only where it is not inside a brace group.

    A cell of the k=1 table carries a \\shortstack{...\\...} with a row break of its own, and
    the table's rows must not be cut there.
    """
    out, buf, depth, i = [], [], 0, 0
    while i < len(s):
        if s[i] == "\\" and depth == 0 and s.startswith(sep, i):
            out.append("".join(buf))
            buf = []
            i += len(sep)
            continue
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in "{}%":
            buf.append(s[i:i + 2])
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        buf.append(s[i])
        i += 1
    out.append("".join(buf))
    return out


def cells_of(line):
    """Count columns in a row: unescaped & outside braces, plus one."""
    n, depth, i = 1, 0, 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "&" and depth == 0:
            n += 1
        i += 1
    return n


def balanced(s, i):
    """At s[i] == '{', return (contents, index just past the closing brace)."""
    assert s[i] == "{"
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced brace")


for p, s in texts.items():
    for m in re.finditer(r"\\begin\{table\}(.*?)\\end\{table\}", s, flags=re.S):
        body = m.group(1)
        if "\\caption" not in body:
            fails.append(f"{os.path.basename(p)}: table without caption")
        if "\\label" not in body:
            fails.append(f"{os.path.basename(p)}: table without label")
    for m in re.finditer(r"\\begin\{(tabular\*?)\}", s):
        i = m.end()
        opt = ""
        if s[i] == "{":
            first, i = balanced(s, i)
            if first.strip() == "\\linewidth":      # tabular* width argument
                opt = first
                if s[i] != "{":
                    continue
                spec, i = balanced(s, i)
            else:
                spec = first
        else:
            continue
        endtag = "\\end{%s}" % m.group(1)
        j = s.find(endtag, i)
        if j < 0:
            fails.append(f"{os.path.basename(p)}: {m.group(1)} without end")
            continue
        ncol = col_count(spec)
        body = s[i:j]
        for raw in split_top(body, "\\\\"):
            line = re.sub(r"\\(toprule|midrule|bottomrule|hline|cmidrule(\([^)]*\))?\{[^}]*\})", "", raw).strip()
            if not line or line.startswith("\\"):
                continue
            if "\\multicolumn" in line:
                continue
            cells = cells_of(line)
            if cells != ncol:
                fails.append(f"{os.path.basename(p)}: tabular row has {cells} cells, spec declares {ncol}: "
                             f"{line[:70]}")


# ---------------------------------------------------------------- 7b. packages
# natbib is loaded by the style file, so the author-year commands are available;
# \bm and \textcite are still unavailable.
for p_, s_ in texts.items():
    for cmd in ("\\bm{", "\\textcite"):
        if cmd in s_:
            fails.append(f"{os.path.basename(p_)}: {cmd} needs a package that the preamble does not load")

# ---------------------------------------------------------------- 8. the vendored style
STYLE = os.path.join(HERE, "style")
STY = os.path.join(STYLE, "conference2027.sty")
BST = os.path.join(STYLE, "conference2027.bst")
READ_ME = os.path.join(STYLE, "README.md")
PINNED = {}
if os.path.exists(READ_ME):
    for m in re.finditer(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", read(READ_ME)):
        PINNED[m.group(1)] = m.group(2)
for name in ("conference2027.sty", "conference2027.bst"):
    path = os.path.join(STYLE, name)
    if not os.path.exists(path):
        fails.append(f"style/{name} is missing: the paper must be measured in the vendored style")
        continue
    if not PINNED:
        fails.append("style/README.md carries no pinned hash, so the vendored style is unverified")
        break
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if name in PINNED and h != PINNED[name]:
        fails.append(f"style/{name} was modified (sha256 {h[:12]} against {PINNED[name][:12]})")
main_src = texts[MAIN]
if "\\usepackage{style/conference2027}" not in main_src:
    fails.append("main.tex does not load style/conference2027")
for bad in ("\\usepackage[margin", "\\usepackage{geometry}", "twocolumn"):
    if bad in main_src:
        fails.append(f"main.tex overrides the vendored layout: {bad}")
if "\\bibliographystyle{style/conference2027}" not in main_src:
    fails.append("main.tex does not use the vendored bibliography style")
if os.path.exists(STY) and "natbib" not in read(STY):
    fails.append("style/conference2027.sty does not load natbib, so \\citet/\\citep are undefined")

# ---------------------------------------------------------------- 9. fingerprints
# Vendor names and machine-written stock phrases are written with a character class
# so this guard does not itself carry the strings it bans; the patterns still match.
BANNED = (r"(Cl[a]ude|Chat[G]PT|GP[T.-]?[4]|Gem[i]ni|Anthro[p]ic|Open[A]I"
          r"|as an [A]I|AI[- ]generated|AI [a]ssistant|large language [m]odel|language [m]odel)")
for p, s in texts.items():
    for m in re.finditer(BANNED, s, flags=re.I):
        line = s[:m.start()].count("\n") + 1
        fails.append(f"{os.path.basename(p)}:{line}: fingerprint '{m.group(0)}'")

# ---------------------------------------------------------------- 9. word count
body = " ".join(strip_comments(texts[p]) for p in files if p != MAIN)
body = re.sub(r"\\(begin|end)\{[^}]*\}", " ", body)
body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", body)
body = re.sub(r"[{}$&\\]", " ", body)
words = len([w for w in body.split() if any(ch.isalpha() for ch in w)])

print(f"files checked: {len(files)}")
print(f"labels: {len(labels)}   citations: {len(cited)} (bib has {len(bibkeys)})")
print(f"body words (LaTeX stripped): {words}")
for w in warns:
    print("WARN:", w)
if fails:
    print(f"\n{len(fails)} FAILURES")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("\nall checks passed")
