"""make_ko_v9.py -- Korean v9 from the English v9's own macro file.

The Korean text carries no number typed by hand: every quantity is a {{Macro}}
placeholder that is filled from paper/numbers.tex, the same file the English paper
is built from. A placeholder with no macro, or a macro written with the wrong case,
stops the script, so the two versions cannot drift silently.

  python3 make_ko_v9.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = os.path.join(HERE, "paper", "numbers.tex")
TPL = os.path.join(HERE, "ko_v9.template.md")
OUT = os.path.join(HERE, "downloads", "paper0-bio-ko-v9.md")

M = {}
FMT = {}
for line in open(NUM):
    m = re.match(r"%\s*([A-Za-z]+)\s*\|\s*(.*?)\s*\|\s*(\S+)\s*$", line)
    if m and m.group(1) not in FMT:
        FMT[m.group(1)] = m.group(3)
        continue
    m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line.strip())
    if m:
        M[m.group(1)] = m.group(2)

text = open(TPL).read()
used = re.findall(r"\{\{([A-Za-z0-9_]+)(?:\|comma)?\}\}", text)
missing = sorted({u for u in used if u not in M})
if missing:
    print("undefined macro in the Korean template:", missing, file=sys.stderr)
    sys.exit(1)

def _fill(m):
    name, kind = m.group(1), m.group(2)
    val = M[name]
    if kind == "comma":
        return format(int(float(val)), ",")
    return val


out = re.sub(r"\{\{([A-Za-z0-9_]+)(?:\|(comma))?\}\}", _fill, text)
left = re.findall(r"\{\{[^}]*\}\}", out)
if left:
    print("unfilled placeholders:", left, file=sys.stderr)
    sys.exit(1)

# a literal "+" in front of a negative value would print "+-": catch it
bad = re.findall(r"\+\s*-\d", out)
if bad:
    print("sign collision (+-):", bad[:5], file=sys.stderr)
    sys.exit(1)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write(out)
print(f"wrote {OUT}: {len(out.splitlines())} lines, {len(set(used))} distinct macros")
