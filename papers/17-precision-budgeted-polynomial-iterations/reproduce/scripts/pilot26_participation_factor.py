#!/usr/bin/env python3
"""
Pilot 26 - what 1.46 is made of, in the continuum.

The floor constant is 6.07 = 1.471 * 2sqrt2 * 1.46 on 240 cells, and pilots 19-22 left the
last factor split as g * m: g = 1.31 the one-step profile factor over 180 cells, m = 1.11 a
multiplicity counted on the loop.  Both were measurements of matrices.  This pilot asks
whether 1.46 is an integral of the spectrum alone.

 [A] The continuum operator.  The one-step response factor is the edge of the skew random
     matrix (F - F^T) o D, whose variance profile is V = 2 D^2.  For a spectrum with
     density rho on its support the Wigner edge of that profile is 2 sqrt(d mu), where mu
     is the top eigenvalue of the pair-kernel operator

         (T f)(s) = int 2 rho(t) (s + t)^{-2} f(t) dt ,

     and the normalisation 2 sqrt2 ||D||_F / sqrt d is 2 sqrt(2 d A) with
     A = int int rho(s) rho(t) (s+t)^{-2}.  So the profile factor is

         g_inf = sqrt( mu / (2 A) ),

     one number from the spectrum and the pair kernel 1/(sigma_i + sigma_j), with no matrix
     sample and no fitted constant.  A two-atom spectrum is a 2 x 2 problem and has a closed
     form; it tends to sqrt2 as the plateau ratio goes to zero.  We evaluate the integral by
     a Nystrom quadrature that keeps every singular value (d_big = 512, 1024, 2048) and
     compare it with the measured g on 12 (family, ell) cells at d = 64 ... 2048.

 [B] Without an eigensolve.  If the operator's top eigenvalue is close to the participation
     of its own row energy, g is a spectral moment ratio: with phi(s) = int V(s,t) rho(t) dt
     and <phi> = 2A, the rank-one value is g = 1 and the row-energy participation is
     g = sqrt(<phi^2>)/<phi>.  We measure how far that and two neighbours sit from g_inf.

 [C] The composite on one design.  For every cell of pilot 22's loop pass we compute
     g_eff = C_total rms(X_0) / (2 sqrt2 rho_cast / u), the measured floor in units of the
     cast's own rms and the state's scale, and split it as g_inf * m.  This says whether the
     median decomposition 1.46 = 1.31 * 1.11 survives when both factors are computed on the
     same cells, and how wide the per-cell product is.  We also test whether m closes as a
     functional of the trajectory's scale factors alone.

Kernel model as in pilots 1-25.  Writes pilot26_results.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot18_c_scaling_and_e5m2_fix as p18  # noqa: E402
from pilot18_c_scaling_and_e5m2_fix import n2, spectra  # noqa: E402
from pilot7_pert_aware_design import pe_coeffs  # noqa: E402

RES = os.path.join(HERE, "pilot26_results.json")
R = {}
FAMS = ("logspace", "plateau", "gap", "power")
ELLS = (1e-1, 1e-2, 1e-3)
DS = (64, 128, 256, 512, 1024, 2048)
SMALL = (1e-4, 1e-6)   # the two-atom family's approach to its limit
K_DEF, CUSH, SAFE = 6, 0.02, 1.01
TWO_SQ2 = 2.0 * np.sqrt(2.0)


def save():
    tmp = RES + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, default=float)
    os.replace(tmp, RES)


# ---------------------------------------------------------------- spectra by formula
def sv_of(kind, d, L):
    """The family's singular values, without building the matrix (only the spectrum)."""
    if kind == "logspace":
        return np.logspace(0.0, np.log10(L), d)
    if kind == "plateau":
        sv = np.ones(d)
        sv[d // 2:] = L
        return sv
    if kind == "gap":
        h = d // 2
        a = np.logspace(0.0, 0.5 * np.log10(L), h)
        b = np.logspace(0.5 * np.log10(L) - 2, np.log10(L), d - h)
        sv = np.concatenate([a, np.clip(b, L, 1.0)])
        return sv / sv[0]
    if kind == "power":
        sv = 1.0 / (1.0 + np.arange(d))
        return np.maximum(sv / sv[0], L)
    raise ValueError(kind)


# ---------------------------------------------------------------- [A] the integral
def pair_kernel(s, t):
    return 1.0 / (s[:, None] + t[None, :]) ** 2


def profile_quantities(sv, iters=200, chunk=512):
    """A = mean(D^2) over the d^2 entries; mu = top eigenvalue of the profile operator."""
    d = sv.size
    s = sv / sv.max()
    w = 1.0 / d
    A = 0.0
    for i0 in range(0, d, chunk):
        A += (w * w * pair_kernel(s[i0:i0 + chunk], s)).sum()
    x = np.ones(d) / np.sqrt(d)
    mu = 0.0
    for _ in range(iters):
        y = np.empty(d)
        for i0 in range(0, d, chunk):
            y[i0:i0 + chunk] = (2.0 * w * pair_kernel(s[i0:i0 + chunk], s)) @ x
        nrm = float(np.linalg.norm(y))
        x = y / nrm
        mu = nrm
    return float(A), float(mu), float(np.sqrt(mu / (2.0 * A)))


def gauss_g(sv, seeds=(0, 1, 2, 3)):
    """The measured one-step factor: skew Gaussian o D, spectral norm of the realisation.

    Up to d = 1024 the matrix is formed and its norm taken exactly; at d = 2048 it is kept
    implicit and the norm is iterated 200 times on the squared operator, which is what the
    memory on the measuring machine allows.  The iterated route was checked against the exact
    one on the same cells before it was used: they agreed to the third digit, and the values
    reported in the table are the exact ones wherever they exist.
    """
    s = sv / sv.max()
    d = s.size
    D = 1.0 / (s[:, None] + s[None, :])
    scale = float(np.linalg.norm(D, "fro") / np.sqrt(d))
    vals = []
    for sd in seeds:
        rs = np.random.RandomState(1000 + sd)
        F = rs.randn(d, d)
        F /= np.sqrt((F ** 2).mean())
        if d <= 1024:
            A = F - F.T
            A *= D
            nrm = float(np.linalg.norm(A, 2))
            del A
        else:
            F *= D
            v = rs.randn(d)
            v /= np.linalg.norm(v)
            for _ in range(200):
                w = F @ v - F.T @ v
                v = F @ w - F.T @ w
                v /= np.linalg.norm(v)
            w = F @ v - F.T @ v
            nrm = float(np.linalg.norm(w))
            del w
        vals.append(nrm / (TWO_SQ2 * scale))
        del F
    return float(np.median(vals)), float(min(vals)), float(max(vals))


def closed_plateau(L):
    """Two atoms of weight 1/2 at 1 and L: A and mu are 2 x 2 closed forms."""
    w1 = w2 = 0.5
    D = np.array([[1.0 / 2.0, 1.0 / (1.0 + L)], [1.0 / (1.0 + L), 1.0 / (2.0 * L)]])
    A = float((np.outer([w1, w2], [w1, w2]) * D ** 2).sum())
    V = 2.0 * D ** 2
    M = V * np.array([w1, w2])[None, :]
    mu = float(np.max(np.linalg.eigvals(M).real))
    return A, mu, float(np.sqrt(mu / (2.0 * A)))


def sectionA():
    print("=" * 118)
    print("[A] g_inf = sqrt(mu / 2A) from the pair-kernel operator, against the measured g")
    print("=" * 118)
    out = {}
    print(f"  {'family':>9} {'ell':>6} {'A':>11} {'mu':>11} {'g_inf':>7} "
          f"{'d=512':>7} {'d=1024':>7} {'d_big':>7}   drift")
    for kind in FAMS:
        for L in ELLS + ((SMALL[0], SMALL[1]) if kind == "plateau" else ()):
            conv = {}
            for db in (512, 1024, 2048):
                A, mu, g = profile_quantities(sv_of(kind, db, L))
                conv[str(db)] = dict(A=A, mu=mu, g_inf=g)
            g_inf = conv["2048"]["g_inf"]
            out[f"{kind}_L{L:g}"] = dict(family=kind, ell=L, continuum=conv, g_inf=g_inf)
            print(f"  {kind:>9} {L:6g} {conv['2048']['A']:11.5g} {conv['2048']['mu']:11.5g} "
                  f"{g_inf:7.3f} {conv['512']['g_inf']:7.3f} {conv['1024']['g_inf']:7.3f} "
                  f"{g_inf:7.3f}   {(g_inf / conv['512']['g_inf'] - 1) * 100:+5.2f}%")
    R["a_continuum"] = out
    A, mu, gp = closed_plateau(SMALL[0])
    A0, mu0, gp0 = closed_plateau(1e-12)
    print(f"\n  two-atom closed form: L={SMALL[0]:g} gives A={A:.6g} mu={mu:.6g} g={gp:.4f};"
          f" L->0 gives {gp0:.4f} = sqrt2")
    print(f"  the plateau family's own quadrature at d=2048: "
          f"{out['plateau_L0.0001']['g_inf']:.4f} (L=1e-4), "
          f"{out['plateau_L1e-06']['g_inf']:.4f} (L=1e-6)  "
          f"[the Nystrom value of the same atoms, no closed form used]")
    R["a_two_atom"] = dict(low_L=dict(A=A, mu=mu, g=gp), limit=gp0,
                           quad_low_L=out["plateau_L0.0001"]["g_inf"],
                           quad_tiny_L=out["plateau_L1e-06"]["g_inf"])
    save()

    # measured g on the same cells, and the ratio to the integral
    print(f"\n  measured g (skew Gaussian o D, median of 4 seeds) and g/g_inf")
    print(f"  {'family':>9} {'ell':>6} " + " ".join(f"{'d=%d' % d:>8}" for d in DS)
          + "   " + " ".join(f"{'r%d' % d:>6}" for d in DS))
    rows = []
    for kind in FAMS:
        for L in ELLS:
            g_inf = out[f"{kind}_L{L:g}"]["g_inf"]
            meas = {}
            for d in DS:
                g, lo, hi = gauss_g(sv_of(kind, d, L))
                meas[str(d)] = dict(g=g, lo=lo, hi=hi, ratio=g / g_inf)
                rows.append(dict(family=kind, ell=L, d=d, g=g, lo=lo, hi=hi, ratio=g / g_inf,
                                 g_inf=g_inf))
            print(f"  {kind:>9} {L:6g} " + " ".join(f"{meas[str(d)]['g']:8.3f}" for d in DS)
                  + "   " + " ".join(f"{meas[str(d)]['ratio']:6.3f}" for d in DS))
    R["a_measured"] = rows
    big = [r for r in rows if r["d"] == 2048]
    rat = [r["ratio"] for r in big]
    print(f"\n  at d=2048 the measured/continuum ratio spans {min(rat):.3f}..{max(rat):.3f}"
          f" (median {float(np.median(rat)):.3f}) over 12 cells")
    per_fam = {}
    for kind in FAMS:
        rr = [r["ratio"] for r in rows if r["family"] == kind]
        per_fam[kind] = dict(median=float(np.median(rr)), lo=min(rr), hi=max(rr))
        print(f"    {kind:>9}: {per_fam[kind]['median']:.3f} "
              f"[{per_fam[kind]['lo']:.3f}, {per_fam[kind]['hi']:.3f}] over d=64..2048")
    R["a_ratio"] = dict(all_median=float(np.median(rat)), all_lo=min(rat), all_hi=max(rat),
                        per_family=per_fam)
    fam2048 = {}
    for kind in FAMS:
        rr = [r["ratio"] for r in big if r["family"] == kind]
        fam2048[kind] = dict(median=float(np.median(rr)), lo=min(rr), hi=max(rr))
    R["a_ratio_2048"] = fam2048
    save()


# ---------------------------------------------------------------- [B] moment ratios
def moment_candidates(sv, chunk=512):
    """g from the pair kernel's row energy, without an eigensolve."""
    d = sv.size
    s = sv / sv.max()
    w = 1.0 / d
    phi = np.empty(d)
    A = 0.0
    for i0 in range(0, d, chunk):
        V = 2.0 * pair_kernel(s[i0:i0 + chunk], s)      # 2 D^2
        A += (w * w * V).sum()
        phi[i0:i0 + chunk] = V @ (w * np.ones(d))
    m2 = float((w * phi ** 2).sum())
    m1 = float((w * phi).sum())
    return dict(
        rank_one=1.0,                                   # mu = <phi> = 2A
        row_max=float(np.sqrt(phi.max() / (2.0 * A))),  # mu <= max phi
        rowcv=float(np.sqrt(1.0 + (phi.std() / phi.mean()) ** 2)),
        A=A, phi_max=float(phi.max()), phi_mean=m1, m2=m2)


def sectionB():
    print("\n" + "=" * 118)
    print("[B] g from spectral moment ratios of the pair kernel, no eigensolve")
    print("    rank_one: g=1 (mu=<phi>);  rowcv: sqrt(1+cv(phi)^2) = sqrt(<phi^2>)/<phi>;")
    print("    row_max: sqrt(max phi / 2A)")
    print("=" * 118)
    print(f"  {'family':>9} {'ell':>6} {'g_inf':>7} {'rank_one':>9} {'rowcv':>7} "
          f"{'row_max':>8}   {'rowcv/g_inf':>11} {'rowmax/g_inf':>12}")
    rows = []
    for kind in FAMS:
        for L in ELLS:
            g_inf = R["a_continuum"][f"{kind}_L{L:g}"]["g_inf"]
            c = moment_candidates(sv_of(kind, 2048, L))
            rows.append(dict(family=kind, ell=L, g_inf=g_inf, **c))
            print(f"  {kind:>9} {L:6g} {g_inf:7.3f} {c['rank_one']:9.3f} {c['rowcv']:7.3f} "
                  f"{c['row_max']:8.3f}   {c['rowcv'] / g_inf:11.3f} "
                  f"{c['row_max'] / g_inf:12.3f}")
    R["b_rows"] = rows
    for key in ("rowcv", "row_max"):
        r = [x[key] / x["g_inf"] for x in rows]
        print(f"\n  {key}/g_inf over 12 cells: {min(r):.3f}..{max(r):.3f} "
              f"(median {float(np.median(r)):.3f})")
        R[f"b_{key}"] = dict(lo=min(r), hi=max(r), median=float(np.median(r)))
    save()


# ---------------------------------------------------------------- [C] the composite
def trajectory_scales(kind, L, d):
    """The 13 injections' states: scale_t = ||D_t||_F/sqrt d for the shipped design."""
    co, _ = pe_coeffs(L, K_DEF, CUSH, SAFE)
    s = sv_of(kind, d, L)
    s = s / s.max()
    out = []
    for t in range(len(co) + 1):
        D = 1.0 / (s[:, None] + s[None, :])
        out.append(float(np.linalg.norm(D, "fro") / np.sqrt(d)))
        if t < len(co):
            a, b, c = co[t]
            s = np.clip(a * s + b * s ** 3 + c * s ** 5, 1e-300, None)
    return out


def sectionC():
    print("\n" + "=" * 118)
    print("[C] the composite on pilot 22's loop cells: g_eff = C_total rms(X0) / (2sqrt2 rho_c/u)")
    print("    split as g_inf * m, with g_inf the integral of [A]")
    print("=" * 118)
    src = next((p for p in (os.path.join(HERE, "pilot22_results.json"),
                            os.path.join(HERE, "..", "results", "pilot22_results.json"))
                if os.path.exists(p)), None)
    if src is None:
        print("  pilot22_results.json missing; the composite cannot be split")
        return
    with open(src) as f:
        p22 = json.load(f)
    rows = []
    print(f"  {'cell':>22} {'C_tot':>6} {'g_eff':>6} {'g0':>6} {'g_inf':>6} {'m':>6} "
          f"{'m_loop':>7} {'Q_scale':>7}")
    for key in sorted(p22["c_cells"]):
        v = p22["c_cells"][key]
        kind, L, d = v["spectrum"], v["ell"], v["d"]
        M, ref, sv = spectra(kind, d, L, 0)
        X0 = M / n2(M)
        rmsX0 = float(np.sqrt((X0 ** 2).mean()))
        cast = [r for r in v["injections"] if r["kind"] == "cast"][0]
        g_inf = R["a_continuum"][f"{kind}_L{L:g}"]["g_inf"]
        g_eff = v["C_total"] * rmsX0 / (TWO_SQ2 * (cast["rho"] / 2.0 ** -v["p"]))
        sc = trajectory_scales(kind, L, d)
        Q = float(sum((x / sc[0]) ** 2 for x in sc[1:]) / len(sc))
        rows.append(dict(cell=key, family=kind, ell=L, d=d, C_total=v["C_total"],
                         g_eff=g_eff, g0=v["g0"], g_inf=g_inf, m=g_eff / g_inf,
                         m_loop=g_eff / v["g0"], Q_scale=Q))
        print(f"  {key:>22} {v['C_total']:6.3f} {g_eff:6.3f} {v['g0']:6.3f} {g_inf:6.3f} "
              f"{g_eff / g_inf:6.3f} {g_eff / v['g0']:7.3f} {Q:7.3f}")
    R["c_rows"] = rows
    g_eff = np.array([r["g_eff"] for r in rows])
    g_inf = np.array([r["g_inf"] for r in rows])
    m = np.array([r["m"] for r in rows])
    m_loop = np.array([r["m_loop"] for r in rows])
    Q = np.array([r["Q_scale"] for r in rows])
    print(f"\n  g_eff  median {np.median(g_eff):.3f}  [{g_eff.min():.3f}, {g_eff.max():.3f}]"
          f"  spread {g_eff.std() / np.median(g_eff) * 100:.1f}%")
    print(f"  g_inf  median {np.median(g_inf):.3f}  [{g_inf.min():.3f}, {g_inf.max():.3f}]"
          f"  spread {g_inf.std() / np.median(g_inf) * 100:.1f}%")
    print(f"  m      median {np.median(m):.3f}  [{m.min():.3f}, {m.max():.3f}]"
          f"  spread {m.std() / np.median(m) * 100:.1f}%   (m_loop median "
          f"{np.median(m_loop):.3f})")
    print(f"  product of the medians: {np.median(g_inf) * np.median(m):.3f} "
          f"(median of the products {np.median(g_eff):.3f})")
    # does m follow the trajectory's scale factors?
    if Q.std() > 0 and len(Q) > 3:
        sl = np.polyfit(Q, m ** 2 - 1.0, 1)
        pred = sl[0] * Q + sl[1]
        ss = 1.0 - float(((m ** 2 - 1.0 - pred) ** 2).sum() /
                         ((m ** 2 - 1.0 - (m ** 2 - 1.0).mean()) ** 2).sum())
        cc = float(np.corrcoef(Q, m ** 2 - 1.0)[0, 1])
        print(f"  m^2 - 1 against the trajectory's mean scale ratio Q: slope {sl[0]:.3f}, "
              f"r = {cc:.3f}, R^2 = {ss:.2f}")
        R["c_mQ"] = dict(slope=float(sl[0]), intercept=float(sl[1]), r=cc, R2=ss)
    print(f"  cell-level: g_eff/g_inf ranges {m.min():.2f}..{m.max():.2f}; "
          f"the two families with a flat input (power, plateau) sit at "
          f"{np.median([r['m'] for r in rows if r['family'] in ('power', 'plateau')]):.2f}")
    R["c_summary"] = dict(
        n=len(rows), g_eff_median=float(np.median(g_eff)),
        g_eff_lo=float(g_eff.min()), g_eff_hi=float(g_eff.max()),
        g_inf_median=float(np.median(g_inf)), g_inf_lo=float(g_inf.min()),
        g_inf_hi=float(g_inf.max()),
        m_median=float(np.median(m)), m_lo=float(m.min()), m_hi=float(m.max()),
        m_loop_median=float(np.median(m_loop)),
        product_of_medians=float(np.median(g_inf) * np.median(m)),
        median_of_products=float(np.median(g_eff)),
        g_eff_cv=float(g_eff.std() / np.median(g_eff)),
        g_inf_cv=float(g_inf.std() / np.median(g_inf)),
        m_cv=float(m.std() / np.median(m)))
    save()


# ---------------------------------------------------------------- [D] verdict
def sectionD():
    print("\n" + "=" * 118)
    print("[D] what the integral closes, and what it does not")
    print("=" * 118)
    a = R["a_ratio"]
    if "c_summary" not in R:
        print("  no composite: pilot 22's cells were not found")
        R["d_verdict"] = dict(g_inf_range=[min(r["g_inf"] for r in R["b_rows"]),
                                            max(r["g_inf"] for r in R["b_rows"])])
        save()
        return
    c = R["c_summary"]
    print(f"  shape: g_inf runs {min(r['g_inf'] for r in R['b_rows']):.2f} to "
          f"{max(r['g_inf'] for r in R['b_rows']):.2f} over the spectrum grid — it follows the "
          f"decades a spectrum spans, not d")
    print(f"  level: at d=2048 the integral reproduces the measured g to "
          f"{a['all_lo']:.2f}..{a['all_hi']:.2f} (median {a['all_median']:.2f}); per family " + ", ".join(
              f"{k} {v['median']:.2f}" for k, v in R["a_ratio_2048"].items()))
    print(f"  composite: median g_eff {c['g_eff_median']:.3f} = g_inf {c['g_inf_median']:.3f} "
          f"x m {c['m_median']:.3f}")
    print(f"  dispersion: g_eff {c['g_eff_cv'] * 100:.0f}%, g_inf {c['g_inf_cv'] * 100:.0f}%, "
          f"m {c['m_cv'] * 100:.0f}% — the reduction moves the shape into g_inf and leaves "
          f"the loop in m")
    R["d_verdict"] = dict(
        g_inf_range=[min(r["g_inf"] for r in R["b_rows"]),
                     max(r["g_inf"] for r in R["b_rows"])],
        composite_median=c["product_of_medians"])
    save()


def main():
    sectionA()
    sectionB()
    sectionC()
    sectionD()
    print("\nwrote", RES)


if __name__ == "__main__":
    main()
