"""Sequential runner for the distilgpt2 k=64 configuration (no child processes:
the sandbox kills pooled children, so this loop runs seeds one after another in
the current process and stores each seed's entry as its own part file).

usage: python run_k64_seq.py 2 3
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "k64_parts")
os.makedirs(PARTS, exist_ok=True)
os.environ["DISTILGPT2_DIR"] = os.environ.get(
    "DISTILGPT2_DIR", "/workspace/work/models/distilgpt2")
sys.path.insert(0, HERE)
import exp12_real_gpt2 as E  # noqa: E402

LR, NREQ, K = 3e-3, 300, 64

for a in sys.argv[1:]:
    seed = int(a)
    out = os.path.join(PARTS, "seed%d.json" % seed)
    if os.path.exists(out):
        d = json.load(open(out))
        if d.get("target_ce"):
            print("skip", seed, d["target_ce"], flush=True)
            continue
    E.RES = out
    t0 = time.time()
    e = E.run("zoa", LR, seed, NREQ, k=K)
    print("seed", seed, "target_ce %.4f base_ce %.4f acc %.4f %.0fs"
          % (e["target_ce"][1], e["base_ce"][1], e["target_acc"][1],
             time.time() - t0), flush=True)
