"""Storage-emulated polar iteration (Paper 17, Eq. 2 and the kernel of Sec. 2) on real LLM momentum
matrices. Reports full-spectrum and design-window errors for bf16 (p=9) and E4M3 (p=5), K=4,
design built for ell0=1e-2 (cushion 0.02, safety 1.01), and compares the window error with the law."""
import sys, glob, json, os, numpy as np
from design import design, orbit_stats
c, lam = 0.142, 0.91
def q(x, p):
    m, e = np.frexp(x); return np.ldexp(np.round(m * 2.0**(p-1)) * 2.0**(1-p), e)
K, ell0 = 4, 1e-2
co = design(ell0, K); _, Sbar, _ = orbit_stats(co, ell0)
def run(M, p):
    X = M / np.linalg.norm(M, 2)
    if p: X = q(X, p)
    for a, b, cc in co:
        A = X.T @ X; B = b*A + cc*(A @ A)
        if p: B = q(B, p)
        X = a*X + X @ B
        if p: X = q(X, p)
    return X
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/*.npy')):
    M = np.load(f); name = os.path.basename(f)[:-4]
    if M.shape[0] < M.shape[1]: M = M.T          # analyse in the m >= n orientation
    m, n = M.shape; rect = m > n
    U, s, Vt = np.linalg.svd(M, full_matrices=False); P = U @ Vt
    sn = s / s[0]; ell = sn[-1]
    w = s >= 0.05 * np.linalg.norm(M)            # the paper's design window (sigma >= 0.05 ||M||_F)
    w2 = sn >= 0.02                              # the K=4 design's own lower edge
    Vw, Vw2 = Vt[w].T, Vt[w2].T
    r = dict(name=name, shape=[m, n], ell=float(ell), frac_window=float(w.mean()), frac_ge_002=float(w2.mean()),
             frac_below_ell0=float((sn < ell0).mean()))
    for tag, p in (('exact', 0), ('bf16', 9), ('e4m3', 5)):
        D = run(M, p) - P
        r[f'{tag}_full'] = float(np.linalg.norm(D, 2))
        r[f'{tag}_win'] = float(np.linalg.norm(D @ Vw, 2)) if Vw.shape[1] else None
        r[f'{tag}_win002'] = float(np.linalg.norm(D @ Vw2, 2))
    for tag, p in (('bf16', 9), ('e4m3', 5)):
        law = c * 2.0**-p * Sbar * (1 + lam * rect)
        r[f'{tag}_law_prec'] = law
        r[f'{tag}_win002_pred_over_meas'] = (r['exact_win002'] + law) / r[f'{tag}_win002']
        r[f'{tag}_full_pred_over_meas'] = None
    rows.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
json.dump(dict(design=dict(K=K, ell0=ell0, Sbar=Sbar, coeffs=co), rows=rows), open(sys.argv[2], 'w'), indent=1)
