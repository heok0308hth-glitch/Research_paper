"""Sequential driver for exp15: runs the remaining (variant, seed) cells in one
process and appends each result to results_moe.json.

usage: python exp15_driver.py <budget_s> variant:lr ... 
       e.g. python exp15_driver.py 240 global:0.003 expert1:0.003 global:0.01
"""
import json
import os
import sys
import time

import numpy as np

import exp15_moe_prefetch as M

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_moe.json")
BUDGET = float(sys.argv[1])
JOBS = [a.split(":") for a in sys.argv[2:]]
SEEDS = [0, 1, 2, 3, 4]
res = json.load(open(PATH)) if os.path.exists(PATH) else {}
t0 = time.time()
for job in JOBS:
    v, lr = job[0], float(job[1])
    seeds = [int(job[2])] if len(job) > 2 else SEEDS
    for s in seeds:
        have = [r for r in res.get(v, []) if r["seed"] == s and abs(r.get("lr", -1) - lr) < 1e-9]
        if have:
            continue
        if time.time() - t0 > BUDGET:
            print("budget reached", flush=True)
            json.dump(res, open(PATH, "w"), indent=1)
            sys.exit(0)
        e = M.run(v, lr, s)
        res.setdefault(v, []).append(e)
        json.dump(res, open(PATH, "w"), indent=1)
        print("%-12s lr %.4g seed %d acc %.4f ood %.4f %s %.0fs" %
              (v, lr, s, e["target_acc"], e["ood_acc"], e["stats"], time.time() - t0),
              flush=True)
print("done")
