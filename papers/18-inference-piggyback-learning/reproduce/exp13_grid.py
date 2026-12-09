"""Grid driver for exp13 (drift guard v2).

Runs the remaining (domain, guard, noise, seed) cells with a small process pool.
Each worker is single-threaded BLAS (the sandbox kills multi-threaded heavy
processes); the parent merges results into results_drift_v2.json, so a run that
hits the time budget can be resumed by calling the script again.

usage: python exp13_grid.py llm|speech|switch [workers] [budget_s]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_drift_v2.json")

GRID = {
    "llm": dict(domain="llm", guards=["none", "v1", "v2", "v3m", "v4", "v5"],
                noises=[0.0, 0.2, 0.4, 0.8], seeds=list(range(7))),
    "speech": dict(domain="speech", guards=["none", "v1", "v2", "v3m", "v5"],
                   noises=[0.0, 0.4, 0.8], seeds=list(range(7))),
    "switch": dict(domain="llm", guards=["none", "v1", "v3m", "v5", "v3r"],
                   noises=[0.0], seeds=list(range(7)), switch_at=1000),
}


def work(spec):
    os.environ["OMP_NUM_THREADS"] = "1"
    import exp13_drift_v2 as E
    dm, g, noise, seed, switch_at = spec
    return E.run(dm, g, noise, seed, switch_at)


def key_of(domain, g, noise, switch_at):
    return f"{domain}|{g}|noise{noise}|switch{switch_at or 0}"


def main():
    mode = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 250.0
    g = GRID[mode]
    res = json.load(open(PATH)) if os.path.exists(PATH) else {}
    todo = []
    for noise in g["noises"]:
        for gu in g["guards"]:
            k = key_of(g["domain"], gu, noise, g.get("switch_at"))
            have = {r["seed"] for r in res.get(k, {}).get("runs", [])}
            for s in g["seeds"]:
                if s not in have:
                    todo.append((g["domain"], gu, noise, s, g.get("switch_at")))
    print("todo", len(todo), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, t): t for t in todo}
        for f in as_completed(futs):
            t = futs[f]
            try:
                o = f.result()
            except Exception as e:                       # keep going, report
                print("FAIL", t, repr(e), flush=True)
                continue
            k = key_of(t[0], t[1], t[2], t[4])
            res.setdefault(k, dict(runs=[]))["runs"].append(o)
            res[k]["runs"].sort(key=lambda r: r["seed"])
            print("%-38s seed %d %.4f rb %s (%.0fs)" % (k, o["seed"], o["score"],
                  o.get("rollbacks"), time.time() - t0), flush=True)
            if time.time() - t0 > budget:
                for ff in futs:
                    ff.cancel()
                break
    json.dump(res, open(PATH, "w"), indent=1)
    left = len(todo) - sum(1 for v in res.values() for _ in v["runs"])
    print("saved; %.0fs; remaining cells judged next call" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
