import os
import re
import sys

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections")


def words(path):
    s = open(path, encoding="utf-8").read()
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", s)
    s = re.sub(r"[{}$&\\]", " ", s)
    return len([w for w in s.split() if any(c.isalpha() for c in w)])


tot, app = 0, 0
for f in sorted(os.listdir(HERE)):
    if not f.endswith(".tex"):
        continue
    v = words(os.path.join(HERE, f))
    if f.startswith("99"):
        app += v
    else:
        tot += v
    print(f"{f:30s} {v:6d}")
print(f"BODY {tot}   APPENDIX {app}   TOTAL {tot + app}")
