"""run_v3.py -- resumable driver for pilot04_v3 settings.

Each setting is a separate process (the sandbox kills a process that runs two
14-minute patch fits).  Existing outputs in results/v3 are skipped, so the driver
can be called again and again until everything is done.

  python3 run_v3.py --workers 2 --budget 280 [--only E21,E22s,...]
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "results", "v3")
os.makedirs(V3, exist_ok=True)
PY = sys.executable
SCRIPT = os.path.join(HERE, "pilot04_v3.py")

DMGS = ["w4a4", "w3a4", "w4a4_ln4", "kv3", "w3g32", "kv4", "w4a4_kv4", "w4a4_pt"]
MODELS = ["distilgpt2", "gpt2", "smollm2"]


def tasks(only=None):
    T = []

    def add(group, out, args):
        if only and group not in only:
            return
        T.append((group, os.path.join(V3, out + ".json"),
                  [PY, SCRIPT] + args))

    # blueprint harm first (cheap, and it decides a paragraph)
    add("E23", "E23_smollm2", ["--exp", "E23", "--model", "smollm2"])
    for m in ("gpt2", "smollm2"):
        add("E24", f"E24_{m}", ["--exp", "E24", "--model", m])
    # online multi-stream
    SM_CAT = ["healthy", "raw", "raw_nocache", "heal", "heal_flush"]
    SM_REAL = ["healthy", "raw", "heal", "cusum", "cusum_flush"]
    for m in MODELS:
        for s in range(5):
            for which in ("cat", "real"):
                if m == "smollm2":
                    # one arm per process: a second model load in the same process is
                    # what the sandbox kills
                    for arm in (SM_CAT if which == "cat" else SM_REAL):
                        add("E21", f"E21_{m}_{which}_s{s}_{arm}",
                            ["--exp", "E21", "--model", m, "--which", which,
                             "--streams", str(s), "--arms", arm])
                else:
                    add("E21", f"E21_{m}_{which}_s{s}",
                        ["--exp", "E21", "--model", m, "--which", which,
                         "--streams", str(s)])
    for m in ("distilgpt2",):
        for s in range(5):
            add("E21", f"E21_{m}_mid_s{s}",
                ["--exp", "E21", "--model", m, "--which", "mid", "--streams", str(s)])
    # gate table
    for seed in (0, 1, 2):
        for state in ("healthy", "damaged"):
            add("E22g", f"E22g_distilgpt2_s{seed}_{state}",
                ["--exp", "E22g", "--model", "distilgpt2", "--seed", str(seed),
                 "--state", state])
    # table 1: 8 damages
    for d in DMGS:
        for seed in (0, 1, 2):
            for st in ("lnbp", "patch"):
                add("E22s", f"E22s_distilgpt2_s{seed}_{d}_{st}",
                    ["--exp", "E22s", "--model", "distilgpt2", "--seed", str(seed),
                     "--dmg", d, "--stage", st])
    # table 3: three models
    for m in MODELS:
        for tag in ("w4", "w3", "w4a4"):
            for seed in (0, 1, 2):
                for st in ("lnbp", "patch"):
                    add("E22m", f"E22m_{m}_s{seed}_{tag}_{st}",
                        ["--exp", "E22m", "--model", m, "--seed", str(seed),
                         "--tag", tag, "--stage", st])
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=280)
    ap.add_argument("--only", default="")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x) or None
    T = [t for t in tasks(only) if not os.path.exists(t[1])]
    tries = {}
    print(f"{len(T)} settings left", flush=True)
    t0 = time.time()
    running = []
    done = failed = 0
    while T or running:
        while T and len(running) < a.workers and time.time() - t0 < a.budget:
            group, out, cmd = T.pop(0)
            logf = open(out + ".log", "w")
            p = subprocess.Popen(cmd, cwd=HERE, stdout=logf, stderr=subprocess.STDOUT)
            running.append((p, out, logf, group))
        if not running:
            break
        time.sleep(2)
        for item in list(running):
            p, out, logf, group = item
            if p.poll() is not None:
                running.remove(item)
                logf.close()
                if p.returncode == 0 and os.path.exists(out):
                    done += 1
                    print(f"ok   {os.path.basename(out)}  ({time.time()-t0:.0f}s)", flush=True)
                else:
                    n = tries.get(out, 0) + 1
                    tries[out] = n
                    if n <= a.retries:
                        T.append((group, out, [x for x in tasks(only)
                                               if x[1] == out][0][2]))
                        print(f"RETRY {os.path.basename(out)} rc={p.returncode}", flush=True)
                    else:
                        failed += 1
                        print(f"FAIL {os.path.basename(out)} rc={p.returncode}", flush=True)
        if time.time() - t0 > a.budget:
            break
    for p, out, logf, group in running:
        p.terminate()
        logf.close()
    print(f"done={done} failed={failed} remaining={len(T)} elapsed={time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
