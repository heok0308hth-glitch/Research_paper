"""Experiment 18 - the drift guard on drift scenarios it was not designed on.

v6 was designed while watching L5 -> L3b.  The review of the preprint asked for a
held-out drift scenario, so this script runs two that were never used in the
design: the reverse change (L5 -> L1, back to the base distribution) and the far
change (L5 -> L6, the out-of-distribution family).  Guards: v6, its baseline v5,
and no guard at all.  Same stream, socket, learning rate and 1,000+1,000 split
as Section 6.4; seeds 0-6.

usage: python exp18_drift_heldout.py <scenario> <guard>
       scenario in {L1, L6}; guard in {v6, v5, none}
"""
import json
import os
import sys
import time

import numpy as np

import exp16_drift_v6 as E16

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_drift_v6_heldout.json")
SEEDS = [0, 1, 2, 3, 4, 5, 6]


def main():
    scen, guard = sys.argv[1], sys.argv[2]
    res = json.load(open(PATH)) if os.path.exists(PATH) else {}
    key = "%s|%s" % (scen, guard)
    done = res.get(key, [])
    have = {r["seed"] for r in done}
    for s in SEEDS:
        if s in have:
            continue
        t0 = time.time()
        o = E16.run("llm", guard, 0.0, s, switch_at=1000, task2=scen)
        o["wall"] = time.time() - t0
        done.append(o)
        res[key] = done
        tmp = PATH + ".tmp"
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, PATH)
        print(key, "seed", s, "score %.4f" % o["score"],
              "shifts", len(o["shifts"]), "rollbacks", o["stats"]["rollbacks"],
              "%.1fs" % o["wall"], flush=True)
    sc = [r["score"] for r in done]
    print(key, "mean %.4f sd %.4f n %d" % (np.mean(sc), np.std(sc), len(sc)))


if __name__ == "__main__":
    main()
