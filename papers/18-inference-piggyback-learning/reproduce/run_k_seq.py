"""Sequential runner for a given probe count (same driver as exp12): appends each
run to results_real.json. usage: python run_k_seq.py <k> <seed> [<seed> ...]"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["DISTILGPT2_DIR"] = os.environ.get("DISTILGPT2_DIR", "/workspace/work/models/distilgpt2")
sys.path.insert(0, HERE)
import exp12_real_gpt2 as E
K = int(sys.argv[1]); LR, NREQ = 3e-3, 300
E.RES = os.path.join(HERE, "results_real.json")
for a in sys.argv[2:]:
    seed = int(a)
    d = json.load(open(E.RES))
    if any(r.get("method") == "zoa" and r.get("k") == K and r.get("seed") == seed
           and r.get("tag") == "main" for r in d["runs"]):
        print("skip", K, seed, flush=True); continue
    t0 = time.time()
    e = E.run("zoa", LR, seed, NREQ, k=K)
    print("k", K, "seed", seed, "ce %.4f acc %.4f %.0fs" %
          (e["target_ce"][1], e["target_acc"][1], time.time() - t0), flush=True)
