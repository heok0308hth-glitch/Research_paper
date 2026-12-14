"""Polar Express greedy minimax quintic design (Amsel et al.), with cushion and safety factor,
as described in Paper 17 Sec. 2; orbit sensitivity S(K), prefix max Sbar(K), exact error E_K."""
import numpy as np
def optimal_quintic(l, u):
    if 1 - 5e-6 <= l / u:
        return (15/8)/u, (-10/8)/u**3, (3/8)/u**5
    q, r = (3*l + 1)/4, (l + 3)/4
    E, old = np.inf, None
    for _ in range(200):
        old = E
        L = np.array([[l, l**3, l**5, 1], [q, q**3, q**5, -1], [r, r**3, r**5, 1], [u, u**3, u**5, -1]])
        a, b, c, E = np.linalg.solve(L, np.ones(4))
        disc = 9*b*b - 20*a*c
        q, r = np.sqrt((-3*b + np.array([-1, 1])*np.sqrt(disc)) / (10*c))
        if abs(old - E) < 1e-15: break
    return a, b, c
def design(ell, K, cushion=0.02, safety=1.01):
    l, u = ell, 1.0; co = []
    for t in range(K):
        a, b, c = optimal_quintic(max(l, cushion*u), u)
        pl = a*l + b*l**3 + c*l**5; pu = a*u + b*u**3 + c*u**5
        s = 2/(pl + pu); a, b, c = a*s, b*s, c*s
        if t < K - 1:  # safety: p(x) -> p(x/s)
            a, b, c = a/safety, b/safety**3, c/safety**5
        co.append((a, b, c))
        lo = a*l + b*l**3 + c*l**5
        xs = np.linspace(l, u, 2001); ys = a*xs + b*xs**3 + c*xs**5
        l, u = max(lo, ys.min()), ys.max()
    return co
def p(co, x): a, b, c = co; return a*x + b*x**3 + c*x**5
def dp(co, x): a, b, c = co; return a + 3*b*x**2 + 5*c*x**4
def orbit_stats(coeffs, ell, grid=400):
    sig = np.unique(np.concatenate([np.geomspace(ell, 1, grid), [ell, 1.0]]))
    xs = [sig]
    for co in coeffs: xs.append(p(co, xs[-1]))
    K = len(coeffs)
    EK = np.max(np.abs(xs[-1] - 1))
    def S(t):  # max over sigma of max_j prod_{l=j..t} |p_l'(x_{l-1})|
        best = np.zeros_like(sig); prod = np.ones_like(sig)
        for l in range(t, 0, -1):
            prod = prod * np.abs(dp(coeffs[l-1], xs[l-1])); best = np.maximum(best, prod)
        return best.max()
    Ss = [S(t) for t in range(1, K+1)]
    return EK, max(Ss), Ss
if __name__ == '__main__':
    for ell, K in [(1e-3, 6), (1e-2, 4), (1e-3, 4), (1e-2, 6), (1e-3, 7)]:
        co = design(ell, K); EK, Sb, Ss = orbit_stats(co, ell)
        print(f'ell={ell} K={K}: E_K={EK:.4e} Sbar={Sb:.2f} prefix S={[round(s,3) for s in Ss]} last={tuple(round(v,4) for v in co[-1])}')
