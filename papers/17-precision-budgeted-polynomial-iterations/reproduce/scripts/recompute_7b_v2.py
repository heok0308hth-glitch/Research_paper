"""7B 84-matrix check of Empirical law 1 exactly as the paper states it:
err ~ E_K + c u Sbar (1 + lambda 1[m>n]),  c=0.142, lambda=0.91, u=2^-p with p from Table 1
(bf16 9, E4M3 5, E2M1 3).  Also rescales the format-independent subspace bound by the grid ratio."""
import json, sys, numpy as np
d = json.load(open(sys.argv[1])); c, lam = 0.142, 0.91
P = {'bf16': 9, 'e4m3': 5, 'e4m3+clamp': 5, 'e2m1': 3, 'e2m1+clamp': 3}
out = {}
for fmt, p in P.items():
    u = 2.0 ** -p
    for grp in ('mlp', 'attn', 'all'):
        rat, sb, bad, sat = [], [], 0, 0
        for name, cell in d['cells'].items():
            g = 'attn' if 'q_proj' in name else 'mlp'
            if grp != 'all' and g != grp: continue
            r = [x for x in cell['runs'] if x['fmt'] == fmt][0]
            err = r['err']
            if err is None or not np.isfinite(err) or err > 1e3: bad += 1; continue
            if err > 1.9: sat += 1; continue
            m, n = cell['shape']; rect = max(m, n) > min(m, n)
            pred = cell['EK'] + c * u * cell['Sbar'] * (1 + lam * rect)
            rat.append(pred / err)
            # bound in JSON is one number per cell (the bf16 cast); scale by grid ratio 2^(9-p)
            if r['suberr'] is not None and np.isfinite(r['suberr']):
                sb.append(r['suberr'] / (cell['bound'] * 2.0 ** (9 - p)))
        rat = np.array(rat)
        res = dict(n_finite=len(rat), blowup=bad, saturated=sat)
        if len(rat):
            res.update(median=round(float(np.median(rat)), 3), within_1_6=round(float(np.mean((rat <= 1.6) & (rat >= 1/1.6))), 3),
                       lo=round(float(rat.min()), 3), hi=round(float(rat.max()), 3),
                       suberr_over_scaled_bound_median=round(float(np.median(sb)), 3) if sb else None,
                       within_scaled_bound=round(float(np.mean(np.array(sb) <= 1)), 3) if sb else None)
        out[f'{fmt}|{grp}'] = res
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, v in out.items(): print(k, v)
