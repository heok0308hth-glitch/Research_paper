"""Check 1 of Appendix J: does q_p meet the hardware grids, and what is the cast rms?

    python3 check_formats.py  ->  results_formats.json
"""
import json
import os

import indep_polar as ip

out = ip.check_formats()
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_formats.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print("format      p   mismatches / 200000   max rel.")
for name in ("e2m1", "e5m2", "e4m3", "bfloat16", "float16", "float32"):
    r = out[name]
    print("%-10s %2d   %6d   %.2e" % (name, r["p"], r["n_mismatch"], r["max_rel"]))
print("q_{p-1} vs E2M1 on [1,5.9]: %.1f%% exact" % (100 * out["e2m1_minus_one_index"]))
print("\ncast rms relative to u/sqrt3 (closed form %.4f)" % out["cast_rms_closed_form"])
for k, v in out["cast_rms"].items():
    print("  %-4s  %.4f   (max rel. error / 2^{1-p} = %.3f)"
          % (k, v["rms_over_u_root3"], v["max_rel_over_2mpp"]))
print("\nwrote", path)
