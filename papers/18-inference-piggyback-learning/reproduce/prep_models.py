"""Pretrain the four frozen backbones once and cache their weights."""
import os

import numpy as np

import pb_core as P
import core_models as CM
import methods as ME

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "models")
os.makedirs(CACHE, exist_ok=True)


def build_cached(domain, seed=0, tap="late"):
    path = os.path.join(CACHE, f"{domain}_s{seed}.npz")
    cfg = CM.DOMAINS[domain]
    core = cfg["model"](np.random.default_rng(seed))
    if os.path.exists(path):
        z = np.load(path)
        for k, v in ME.named_params(core).items():
            v.d = z[k].copy()
    else:
        ME.train_bp(domain, core, ME.params_of(core), cfg["base"],
                    int(cfg["pre"]), lr=4e-3, batch=64, seed=seed)
        np.savez(path, **{k: v.d for k, v in ME.named_params(core).items()})
    return P.PB(domain, core, tap)


if __name__ == "__main__":
    for dm in ["vision", "llm", "diffusion", "speech"]:
        pb = build_cached(dm, 0)
        cfg = CM.DOMAINS[dm]
        A, B = P.init_socket(np.random.default_rng(0), pb.d, 8)
        print(dm, "base", round(P.score(pb, A, B, cfg["base"]), 4),
              "target-before", round(P.score(pb, A, B, cfg["target"]), 4),
              "ood-before", round(P.score(pb, A, B, cfg["ood"]), 4),
              "tail", pb.tail_params(), "backbone", pb.backbone_params(), flush=True)
