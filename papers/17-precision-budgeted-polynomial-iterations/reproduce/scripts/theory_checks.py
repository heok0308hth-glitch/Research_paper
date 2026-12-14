import numpy as np, json, os
rng = np.random.default_rng(0); out = {}
# --- Paper 17: Remark 1, first-order response of polar at Q=[e1,e2], E=t(e1 e2^T + e3 e1^T)
def polar(A):
    U, s, Vt = np.linalg.svd(A, full_matrices=False); return U @ Vt
Q = np.eye(3)[:, :2]
for t in (1e-1, 1e-2, 1e-3):
    E = t * (np.outer(np.eye(3)[0], np.eye(2)[1]) + np.outer(np.eye(3)[2], np.eye(2)[0]))
    d = np.linalg.norm(polar(Q + E) - polar(Q), 2)
    smin = np.linalg.svd(Q + E, compute_uv=False).min()
    out[f'p17_remark1_t={t}'] = dict(ratio_to_Li=d / (2 * np.linalg.norm(E, 2) / (1 + smin)), first_order=d / t)
# random search: sup ||Dpolar(Q)[E]||/||E|| for 4x2 (conjecture 2/sqrt3=1.1547), and square 4x4 (=1)
def Dpolar(Q, E):
    F = Q.T @ E; P = np.eye(Q.shape[0]) - Q @ Q.T
    return Q @ ((F - F.T) / 2) + P @ E
for (m, n) in [(4, 2), (6, 3), (4, 4)]:
    Qm = np.linalg.qr(rng.standard_normal((m, n)))[0]; best = 0
    for _ in range(20000):
        E = rng.standard_normal((m, n)); best = max(best, np.linalg.norm(Dpolar(Qm, E), 2) / np.linalg.norm(E, 2))
    # local ascent
    E = rng.standard_normal((m, n))
    for it in range(4000):
        G = rng.standard_normal((m, n)) * 0.02; E2 = E + G
        if np.linalg.norm(Dpolar(Qm, E2), 2) / np.linalg.norm(E2, 2) > np.linalg.norm(Dpolar(Qm, E), 2) / np.linalg.norm(E, 2): E = E2
    best = max(best, np.linalg.norm(Dpolar(Qm, E), 2) / np.linalg.norm(E, 2))
    out[f'p17_sup_first_order_{m}x{n}'] = best
out['p17_2_over_sqrt3'] = 2 / np.sqrt(3)
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'theory_checks.json'), 'w'), indent=1, default=float)
