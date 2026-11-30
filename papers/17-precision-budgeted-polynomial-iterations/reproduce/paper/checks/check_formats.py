"""Which q_p reproduces each hardware significand, and the rms of the cast."""
import json, numpy as np
from kernel import q, hw_round
rng = np.random.default_rng(0)
# normal-range samples, log-uniform over two binades well inside every format
x = np.exp(rng.uniform(np.log(0.6), np.log(5.0), 200000)) * rng.choice([-1, 1], 200000)
res = {}
for name in ["E2M1", "E5M2", "E4M3", "bf16", "fp16", "fp32"]:
    h = hw_round(x, name)
    match = {p: float(np.mean(q(x, p) == h)) for p in range(2, 27)}
    best = max(match, key=match.get)
    res[name] = {"p_matching": best, "fraction_equal": match[best],
                 "fraction_equal_at_p_minus_1": match.get(best - 1)}
# rms relative cast error of q_p against u/sqrt(3), u = 2^-p
y = np.exp(rng.uniform(0, np.log(2.0) * 20, 400000))
rms = {}
for p in [4, 5, 8, 11]:
    r = (q(y, p) - y) / y
    rms[p] = float(np.sqrt(np.mean(r ** 2)) / (2.0 ** -p / np.sqrt(3)))
res["cast_rms_over_u_sqrt3"] = rms
res["sqrt(3/(2 ln 2))"] = float(np.sqrt(3 / (2 * np.log(2))))
res["max_rel_err_over_2^(1-p)"] = {p: float(np.max(np.abs((q(y, p) - y) / y)) / 2.0 ** (1 - p)) for p in [4, 5, 8]}
print(json.dumps(res, indent=1))
json.dump(res, open("out_formats.json", "w"), indent=1)
