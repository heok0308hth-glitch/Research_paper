#!/usr/bin/env python3
"""
Verify the body numbers of tmlr/main.tex against the result JSONs.

  numbers_ledger.json   one entry per number quoted in the body:
                        {id, where, claim, printed, file, kind, ...}
                          kind=value   pointer -> numeric field, compared with `tol`
                                       (multiplied by `percent` when given, e.g. 100
                                       for a field stored as a fraction)
                          kind=token   the token appears in the raw text of `file`
                          kind=derived the value is produced by a named script

Exit code 0 when nothing fails.  Writes numbers_ledger.md next to this script.

Usage
    python3 verify_numbers.py            # table on stdout, markdown written
    python3 verify_numbers.py --quiet    # failures only
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
LEDGER = os.path.join(HERE, "numbers_ledger.json")
MD = os.path.join(HERE, "numbers_ledger.md")


def resolve(obj, pointer):
    """Resolve a dotted pointer.  Keys may themselves contain dots (L0.001_K6), so a
    part that does not resolve is joined with the next part until it does."""
    cur = obj
    parts = pointer.split(".")
    i = 0
    while i < len(parts):
        if isinstance(cur, list):
            cur = cur[int(parts[i])]
            i += 1
            continue
        key = parts[i]
        while key not in cur and i + 1 < len(parts):
            i += 1
            key = key + "." + parts[i]
        cur = cur[key]
        i += 1
    return cur


def locate(name):
    """Find a result file in either layout: the working tree (../data, ../reproduce/independent,
    which the sources sit beside) or the distributed archive (../results, ../independent)."""
    cands = [name,
             name.replace("../reproduce/", "../"),
             os.path.join("..", "results", os.path.basename(name)),
             os.path.join("..", "data", os.path.basename(name)),
             os.path.join("..", "independent", os.path.basename(name)),
             os.path.join("..", "reproduce", "results", os.path.basename(name))]
    for c in cands:
        p = os.path.normpath(os.path.join(HERE, c))
        if os.path.exists(p):
            return p
    return None


def check(entry):
    if entry.get("skip"):
        return "skipped", "no machine check by design"
    path = locate(entry["file"])
    if path is None:
        return "fail", "missing file " + entry["file"]
    if entry["kind"] == "value":
        obj = json.load(open(path, encoding="utf-8"))
        try:
            got = resolve(obj, entry["pointer"])
        except (KeyError, IndexError, ValueError) as exc:
            return "fail", "pointer %s: %s" % (entry["pointer"], exc)
        if entry.get("percent"):
            got = got * entry["percent"]
        want = float(entry["pattern"]) if "pattern" in entry else float(
            entry["printed"].replace(",", "").replace(" ", ""))
        tol = float(entry.get("tol", 0.0))
        if abs(got - want) <= tol:
            return "pass", "%.6g (tol %g)" % (got, tol)
        return "fail", "field is %.6g, printed %.6g (tol %g)" % (got, want, tol)
    if entry["kind"] == "todo":
        return "pending", entry.get("note", "no artifact")
    if entry["kind"] == "token":
        txt = open(path, encoding="utf-8").read()
        tok = entry["token"]
        if tok in txt:
            n = txt.count(tok)
            return "pass", "token found (%dx in %s)" % (n, entry["file"])
        return "fail", "token %r not in %s" % (tok, entry["file"])
    return "skipped", "kind %s" % entry["kind"]


def main():
    quiet = "--quiet" in sys.argv
    ledger = json.load(open(LEDGER, encoding="utf-8"))
    rows, counts = [], {"pass": 0, "fail": 0, "pending": 0, "skipped": 0}
    for e in ledger["entries"]:
        status, detail = check(e)
        counts[status] = counts.get(status, 0) + 1
        rows.append((e, status, detail))
        if not quiet or status != "pass":
            print("%-14s %-12s %-8s %s" % (e["id"], e["where"], status, detail))
    print("\n%d pass, %d fail, %d pending, %d skipped" % (
        counts["pass"], counts["fail"], counts["pending"], counts["skipped"]))
    with open(MD, "w", encoding="utf-8") as f:
        f.write("# 수치 대장 — 본문 수치 대 원자료 (자동 생성: verify_numbers.py)\n\n")
        f.write("| id | 위치 | 주장 | 인쇄값 | 원자료 | 확인 |\n|---|---|---|---|---|---|\n")
        for e, status, detail in rows:
            f.write("| %s | %s | %s | `%s` | `%s`%s | %s %s |\n" % (
                e["id"], e["where"], e["claim"], e["printed"], e["file"],
                ":" + e.get("pointer", e.get("token", "")) if e["kind"] in ("value", "token") else "",
                {"pass": ("확인(값)" if e["kind"] == "value" else "확인(문자열)"), "fail": "실패",
                 "pending": "보류"}.get(status, status), detail))
        f.write("\n총 %d항목: %d 확인, %d 실패, %d 보류(원자료 미특정·산출물 부재), %d 건너뜀.\n" % (
            len(rows), counts["pass"], counts["fail"], counts["pending"], counts["skipped"]))
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
