"""Experiment 8 - measured wall time and memory of one piggybacked step.

Everything else in the cost section is an architectural estimate.  This measures
the reference implementation instead:

  * tracemalloc peak of one request, split into the inference, the k latent rows
    and the probe evaluation, for the dense, structured and fused-streaming
    probes.
  * perf_counter per request for 200 requests, for the same variants.
  * the marginal cost of one extra tail row (the slope over 1, 9, 33, 65, 129,
    257 rows), which is what the architecture model actually parameterises.

The numpy reference has a large constant overhead per call, so ratios are only
meaningful where the arithmetic dominates; the per-row slope is the quantity to
compare with the model.

usage: python exp8_profile.py
"""
import json
import os
import time
import tracemalloc

import numpy as np

import pb_core as P
import piggyback as PG
import core_models as CM
from prep_models import build_cached

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_profile.json")
TASK = {"vision": "thinInvert", "llm": "L5", "diffusion": "tight", "speech": "S4"}


def peak(fn, n=20):
    tracemalloc.start()
    for _ in range(2):
        fn()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    for _ in range(n):
        fn()
    cur, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return (pk - base) / 1e3                     # KB above the steady state


def timed(fn, n=60):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1e3   # ms


def main():
    out = {}
    for dm in ["llm", "vision", "speech", "diffusion"]:
        pb = build_cached(dm, tap="late")
        cfg = CM.DOMAINS[dm]
        x, y = cfg["batch"](np.random.default_rng(1), TASK[dm], 1)
        A, B = P.init_socket(np.random.default_rng(0), pb.d, 8)
        rng = np.random.default_rng(3)
        k = 32
        h = pb.prefix(x)
        rows_A = np.stack([A] * (2 * k + 1))
        rows_B = np.stack([B] * (2 * k + 1))
        rec = {}

        rec["infer_ms"] = timed(lambda: pb.infer(x, A, B))
        rec["infer_mem_kb"] = peak(lambda: pb.infer(x, A, B))
        rec["dense_ms"] = timed(lambda: PG.ghost_step(pb, x, y, A, B, 1e-2, rng, "two", k=k))
        rec["dense_mem_kb"] = peak(lambda: PG.ghost_step(pb, x, y, A, B, 1e-2, rng, "two", k=k))
        rec["struct_ms"] = timed(lambda: PG.ghost_step_struct(pb, x, y, A, B, 1e-2, rng, "two", k=k))
        rec["struct_mem_kb"] = peak(lambda: PG.ghost_step_struct(pb, x, y, A, B, 1e-2, rng, "two", k=k))
        rec["stream_ms"] = timed(lambda: PG.ghost_step_stream(pb, x, y, A, B, 1e-2, rng, "two", k=k, block=256))
        rec["stream_mem_kb"] = peak(lambda: PG.ghost_step_stream(pb, x, y, A, B, 1e-2, rng, "two", k=k, block=256))
        rec["bp_ms"] = timed(lambda: PG.socket_bp_step(pb, x, y, A, B))

        # marginal cost of one tail row
        slope = {}
        for nr in [1, 9, 33, 65, 129, 257]:
            As = np.stack([A] * nr)
            Bs = np.stack([B] * nr)
            slope[nr] = timed(lambda: pb.tail_stacked(h, As, Bs), n=25)
        rec["tail_rows_ms"] = slope
        rec["tail_row_slope_ms"] = float(np.polyfit(list(slope.keys()),
                                                    list(slope.values()), 1)[0])

        # what the model predicts for one row and for the whole step
        n_tok = h.shape[1]
        d, V = (h.shape[-1], pb.head_matrix().shape[1]) if pb.head_matrix() is not None else (h.shape[-1], None)
        rec["tokens"] = int(n_tok)
        rec["head_V"] = int(V) if V else None
        out[dm] = rec
        print(dm, {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                   for kk, vv in rec.items() if kk != "tail_rows_ms"}, flush=True)
        print("   tail rows ms", {kk: round(vv, 3) for kk, vv in slope.items()}, flush=True)
    out["synthetic"] = synthetic()
    json.dump(out, open(OUT, "w"), indent=1)
    print("saved", OUT)




def synthetic():
    """Arithmetic-dominated head: does the rank-1 probe really cut the work?

    A head of the size the model uses (d=256, V=4096, T=64) with random weights,
    so that Python overhead is negligible and only the arithmetic is timed.
    """
    rng = np.random.default_rng(0)
    d, V, T, k = 256, 4096, 64, 32
    h = rng.normal(size=(1, T, d))
    W = rng.normal(size=(d, V)) / np.sqrt(d)
    A = rng.normal(0, 0.02, (d, 8))
    B = rng.zeros((8, d)) if hasattr(rng, "zeros") else np.zeros((8, d))
    base = h @ A @ B
    y0 = (h + base) @ W
    rows = np.stack([h[0] + base[0]] * (2 * k + 1))[None].reshape(2 * k + 1, 1, T, d)

    def dense():
        return np.matmul(rows, W)

    def struct():
        out = []
        u = h @ A
        for j in range(k):
            w = rng.choice([-1.0, 1.0], d)
            s = rng.choice([-1.0, 1.0], 8)
            s2 = rng.choice([-1.0, 1.0], 8)
            v = rng.choice([-1.0, 1.0], d)
            a = h @ w
            b = u @ s2
            q = B.T @ s
            delt = (a[..., None] * (q @ W)) + (b[..., None] * (v @ W))
            out.append((y0 + 1e-2 * delt).sum() + (y0 - 1e-2 * delt).sum())
        return np.array(out)

    t_d = timed(dense, n=5)
    t_s = timed(struct, n=5)
    fl_d = 2 * (2 * k + 1) * T * d * V
    fl_s = 2 * (k * (2 * d * V + 2 * T * d + 2 * T * 8) + 2 * T * d * 8)
    print("synthetic dense %.1f ms (%.2f GFLOP)  struct %.1f ms (%.2f GFLOP)  "
          "ratio %.1fx / %.1fx" % (t_d, fl_d / 1e9, t_s, fl_s / 1e9,
                                   fl_d / fl_s, t_d / t_s))
    return dict(dense_ms=t_d, struct_ms=t_s, dense_gflop=fl_d / 1e9,
                struct_gflop=fl_s / 1e9, flop_ratio=fl_d / fl_s, time_ratio=t_d / t_s)


if __name__ == "__main__":
    main()
