"""v7_ec_streams.py -- E-C: 20 streams on the 6-layer model (review v6, item E-C.1).

The five-stream online protocol can only reach a two-sided sign-test p of 0.0625.
This script keeps those five stream specs as streams 0-4 (so every v6 number stays
inside the set) and adds fifteen more from the same two books at different offsets,
then re-runs the whole 'cat' arm set on all twenty.

Writes results/v7/ec_cat20.json after every stream (resumable).
"""
import gc
import json
import math
import os
import sys
import time

import numpy as np

import bio_lib as B
import bio_lib3 as B3
import pilot04_v3 as P4

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results", "v7")
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "ec_cat20.json")
T0 = time.time()
MODEL = sys.argv[1] if len(sys.argv) > 1 else "distilgpt2"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "cat"
NSTREAM = int(sys.argv[3]) if len(sys.argv) > 3 else 20


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- stream specs
def stream_specs(n):
    """The original five, then offsets that keep clear of them."""
    base = list(P4.STREAMS)
    extra = []
    for book, book2, starts in (
        ("smith", "alice", (0.05, 0.12, 0.18, 0.33, 0.40, 0.46, 0.60, 0.66, 0.78)),
        ("alice", "smith", (0.05, 0.12, 0.22, 0.40, 0.48, 0.70)),
    ):
        for s in starts:
            extra.append(dict(book=book, start=s, book2=book2,
                              start2=round((0.21 + 0.37 * s) % 0.8, 3)))
    return (base + extra)[:n]


def jload(path):
    if os.path.exists(path):
        try:
            return json.load(open(path))
        except Exception:
            return {}
    return {}


def jsave(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- run
def main():
    specs = stream_specs(NSTREAM)
    lm = B3.load3(MODEL)
    cfg = dict(P4.ON_CFG[MODEL])
    ids = B.text_ids(lm)
    mu, sd, _ = B3.healthy_reference(lm, B.windows(ids, 4, 128,
                                                   start=int(len(ids) * 0.45), stride=991))
    ref = dict(mu=mu, sigma=sd, thr=mu + 3.0 * sd)
    del lm
    gc.collect()
    B.M.trim()

    out = jload(OUT)
    out.setdefault("model", MODEL)
    out.setdefault("which", WHICH)
    out.setdefault("ref", ref)
    out.setdefault("cfg", cfg)
    out.setdefault("steps_per_chunk", P4.ON_STEPS[MODEL])
    out.setdefault("streams", [])
    out.setdefault("arms", {})
    done = {s["idx"] for s in out["streams"]}
    log("ref", ref, "done", sorted(done))

    arms = P4.ARM_SETS[WHICH]
    if MODEL != "distilgpt2":
        drop = {"healthy_nocache"}
        arms = [a for a in arms if a.name not in drop]
    sel = os.environ.get("ARMS")
    if sel:
        keep = {x.strip() for x in sel.split(",") if x.strip()}
        arms = [a for a in arms if a.name in keep]

    for si in range(len(specs)):
        if si in done:
            continue
        spec = specs[si]
        lm0 = B3.load3(MODEL)
        stream = P4.stream_of(lm0, spec, cfg)
        del lm0
        gc.collect()
        B.M.trim()
        if len(stream) < cfg["pre"] + cfg["n_healthy"] + cfg["n_dam"] + cfg["n_alice"]:
            log("stream", si, "too short", len(stream), "- skipped")
            continue
        out["streams"].append(dict(idx=si, **spec, n_tok=int(len(stream))))
        for arm in arms:
            nocache = arm.name.endswith("nocache")
            r = P4.run_arm(MODEL, stream, cfg, arm, ref, P4.ON_STEPS[MODEL], nocache=nocache)
            r["stream"] = si
            out["arms"].setdefault(arm.name, []).append(r)
            s = r["summary"]
            log(MODEL, WHICH, f"s{si}", arm.name,
                {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                 if k in ("damaged", "switch", "last8", "first4", "on_frac", "lat", "repairs")})
        jsave(out, OUT)
        log("saved", si, len(out["streams"]))


if __name__ == "__main__":
    main()
