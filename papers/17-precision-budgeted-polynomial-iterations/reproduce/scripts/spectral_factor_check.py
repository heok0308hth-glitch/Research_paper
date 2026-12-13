#!/usr/bin/env python3
"""
Spectral factor of the floor constant: closed form, asymptotics, verification.

Question.  The dimension-normalized floor constant of the paper is
6.07 = 1.471 * 2 sqrt2 * 1.46, and the last factor is what a real spectrum does to the
exchangeable response 2 sqrt2.  Pilot 26 reduced it to an integral of the spectrum,

    g(inf) = sqrt( mu / (2A) ),   mu = lambda_max(T_rho),  T_rho f(s) = 2 int rho(t)/(s+t)^2 f(t) dt,
    A = int int rho(s) rho(t)/(s+t)^2,

whose value moved from 1.0 (power) to 2.03 (three-decade logspace).  This script does four
things that pilot 26 did not:

 [A] Algebra.  g is the square root of the ratio of the top eigenvalue of T_rho to its mean
     (the Rayleigh quotient of the flat vector).  Hence g >= 1 always, with equality iff the
     flat vector is the top eigenvector, i.e. iff the response is exchangeable.  Written this
     way the factor is a shape functional of rho alone, with no matrix and no fitted number;
     we verify it against the spectral norm of a realized skew Gaussian on eight spectra.

 [B] Closed forms.  Two regimes are exact in the limit and are the reason one constant cannot
     cover a family of spectra.
       (i)  a fixed-mass corner.  If the pair kernel is peaked on atoms of total mass a (two
            atoms with weights (1-a, a), the second at ell -> 0), then mu ~ a/(2 ell^2) and
            2A ~ a^2/(2 ell^2), so g -> a^(-1/2).  The shipped two-plateau family has a = 1/2
            and g -> sqrt2 = 1.4142; the clipped power family piles nearly all its mass at ell
            and g -> 1.  The measured matrix norm follows the same law in a.
       (ii) a log-uniform density.  Writing L = ln(1/ell), s = ell^u maps the density to the
            uniform measure du and the kernel to (ell(e^a+e^b))^-2 with a = L(1-u):
                A = J(L)/(ell^2 L^2),      mu = 2 lam(L)/(ell^2 L),
            where J(L) = int_0^L int_0^L (e^a+e^b)^-2 and lam(L) is the top eigenvalue of that
            kernel on [0,L]^2.  Both saturate: J(inf) = ln 2 - 1/2 = 0.193147 exactly, and
            lam(L) -> lam_inf = 0.1147 (a pure number of the kernel, not of the data).  Hence
                g^2 ~ (lam_inf / (ln 2 - 1/2)) ln(1/ell) = 0.5940 ln(1/ell),
                g ~ 0.771 sqrt(ln(1/ell)),
            so a log-uniform spectrum's constant is not bounded: it grows like the square root
            of the dynamic range it spans.  This is the 8.96-vs-5.98 difference in one line.

 [C] Verification.  The two closed forms and the quadrature are compared with the measured
     skew-Gaussian norm on the spectra the paper uses, on two Marchenko-Pastur shapes, on a
     linear ramp and on a bimodal spectrum, at d = 256 ... 1024 (2048/4096 for the log case);
     and with the measured floor constants of the CPU table and of the T4 replication
     (5.98 two-plateau against 8.96 logspace).

 [D] The boundary.  What the shape functional does NOT close: the local blank between the
     measured norm and the profile edge on log-uniform spectra (2.2% at d = 512 rising to 6.9%
     at d = 4096, where it saturates), and the loop's residual multiplicity m, which on pilot
     22's sixteen per-injection cells runs 0.89 ... 1.86 and is not a function of the spectrum.

 [E] Real spectra.  On pilot 21's real Muon momenta the singular values reach 1e-10, so g is
     unbounded (11.3 with no floor, 4.3 ... 7.2 with a 1e-4 floor): the shape functional and the
     Frobenius normalisation both lose their meaning there, and the synthetic constant must not
     be quoted for real data (the paper's actual-E route is the one that carries).

 [F] The second profile.  The response of the *actual* p-bit cast error against a matched-rms
     Gaussian at the same spectrum: 1.00 on plateau, 1.02 on logspace, 1.37 on power, 0.73-0.77
     on real momenta.  So the residual m is the exchangeability defect of the cast error and not
     a loop multiplicity, and a constant that is a function of rho alone cannot absorb it.

Writes spectral_factor_results.json.  Nothing in tmlr/ is touched.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SFQ_OUT") or os.path.join(HERE, "spectral_factor_results.json")


def _find(name):
    """Input file beside the script (working tree, archive scripts/) or in results/ (archive)."""
    for d in (HERE, os.path.join(HERE, "..", "results"), os.path.join(HERE, "..")):
        p = os.path.normpath(os.path.join(d, name))
        if os.path.exists(p):
            return p
    return os.path.join(HERE, name)
R = {}
TWO_SQ2 = 2.0 * np.sqrt(2.0)
MANT = np.sqrt(3.0 / (2.0 * np.log(2.0)))          # 1.47107, cast rms relative to u/sqrt3
J_INF = np.log(2.0) - 0.5                          # exact


def save():
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, default=float)
    os.replace(tmp, OUT)


# ------------------------------------------------------------------ spectra
def mp_quantiles(d, gamma):
    """Marchenko-Pastur eigenvalue quantiles (sigma=1), largest first, as singular values^2."""
    a, b = (1.0 - np.sqrt(gamma)) ** 2, (1.0 + np.sqrt(gamma)) ** 2
    x = np.linspace(a, b, 200001)[1:-1]
    dens = np.sqrt(np.maximum((b - x) * (x - a), 0.0)) / (2.0 * np.pi * gamma * x)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(x))])
    cdf /= cdf[-1]
    q = 1.0 - (np.arange(d) + 0.5) / d
    return np.interp(q, cdf, x)                    # descending


def sv_of(kind, d, ell):
    """Singular values of the family, normalized to max one."""
    if kind == "logspace":
        return np.logspace(0.0, np.log10(ell), d)
    if kind == "plateau":
        sv = np.ones(d)
        sv[d // 2:] = ell
        return sv
    if kind == "gap":
        h = d // 2
        a = np.logspace(0.0, 0.5 * np.log10(ell), h)
        b = np.logspace(0.5 * np.log10(ell) - 2, np.log10(ell), d - h)
        return np.concatenate([a, np.clip(b, ell, 1.0)]) / 1.0
    if kind == "power":
        sv = 1.0 / (1.0 + np.arange(d))
        return np.maximum(sv, ell)
    if kind == "ramp":                              # uniform density on [ell, 1]
        return np.linspace(1.0, ell, d)
    if kind == "bimodal":
        h = d // 2
        a = np.logspace(0.0, np.log10(0.5), h)
        b = np.logspace(np.log10(0.05), np.log10(ell), d - h)
        return np.concatenate([a, b])
    if kind.startswith("mp"):
        gamma = float(kind[2:])
        lam = mp_quantiles(d, gamma)
        return np.sqrt(lam / lam[0])
    raise ValueError(kind)


# ------------------------------------------------------------------ the operator
def pair_quantities(sv, iters=400, chunk=768):
    """A and mu of the profile operator as the paper defines them; g = sqrt(mu/2A)."""
    d = sv.size
    s = sv / sv.max()
    w = 1.0 / d
    A = 0.0
    for i0 in range(0, d, chunk):
        K = 1.0 / (s[i0:i0 + chunk, None] + s[None, :]) ** 2
        A += (w * w * K).sum()
        del K
    x = np.ones(d) / np.sqrt(d)
    mu = 0.0
    for _ in range(iters):
        y = np.empty(d)
        for i0 in range(0, d, chunk):
            K = 1.0 / (s[i0:i0 + chunk, None] + s[None, :]) ** 2
            y[i0:i0 + chunk] = (2.0 * w * K) @ x
            del K
        nrm = float(np.linalg.norm(y))
        x = y / nrm
        mu = nrm
    return float(A), float(mu), float(np.sqrt(mu / (2.0 * A)))


def g_measured(sv, seeds=(0, 1, 2, 3), iters=300, dtype=np.float64):
    """The measured one-step factor: spectral norm of skew(Gaussian) o D over 2 sqrt2 ||D||_F/sqrt d.

    The norm is taken by power iteration on the implicit operator v -> D o (F v) - D o (F^T v),
    which pilot 26 checked against the exact norm where the matrix fits in memory.
    """
    s = sv / sv.max()
    d = s.size
    D = 1.0 / (s[:, None] + s[None, :])
    scale = float(np.linalg.norm(D, "fro") / np.sqrt(d))
    vals = []
    rs = np.random.RandomState(7000)
    for _ in seeds:
        F = rs.randn(d, d)
        F /= np.sqrt(float((F ** 2).mean()))
        M = D * F
        M -= D * F.T                                # M = D o (F - F^T), skew
        del F
        v = rs.randn(d)
        v /= np.linalg.norm(v)
        nrm2 = 0.0
        for _ in range(iters):
            wv = M @ v
            uv = M @ wv                             # M^2 v = -M^T M v
            nrm2 = float(np.linalg.norm(uv))
            v = uv / nrm2
        vals.append(np.sqrt(nrm2) / (TWO_SQ2 * scale))
        del M
    return float(np.median(vals)), float(min(vals)), float(max(vals))


# ------------------------------------------------------------------ [A]
FAMS = ("plateau", "gap", "logspace", "power", "ramp", "bimodal", "mp0.25", "mp0.5")


def sectionA():
    print("=" * 120)
    print("[A] g = sqrt(lambda_max(T) / <1,T1>) : the shape functional, and its agreement with a")
    print("    realized skew Gaussian.  d = 1024, ell = 1e-2 except where the family fixes ell.")
    print("=" * 120)
    rows = []
    print(f"  {'family':>9} {'d':>5} {'g_inf':>7} {'measured':>9} {'min':>7} {'max':>7} {'ratio':>7}")
    for kind in FAMS:
        ell = 1e-2 if kind not in ("mp0.25", "mp0.5") else 1.0
        for d in (256, 512, 1024):
            sv = sv_of(kind, d, ell)
            A, mu, g = pair_quantities(sv)
            gm, lo, hi = g_measured(sv)
            rows.append(dict(family=kind, d=d, g_inf=g, A=A, mu=mu, measured=gm, lo=lo, hi=hi,
                             ratio=gm / g, ell=float(sv.min() / sv.max())))
            print(f"  {kind:>9} {d:5d} {g:7.3f} {gm:9.3f} {lo:7.3f} {hi:7.3f} {gm / g:7.3f}")
    R["a_rows"] = rows
    # bound g >= 1
    print(f"\n  g >= 1 on every cell: min g = {min(r['g_inf'] for r in rows):.4f}"
          f"  (the flat vector is the top eigenvector only for an exchangeable response)")
    R["a_min_g"] = min(r["g_inf"] for r in rows)

    # exact cross-check of the iterated mu against a dense eigensolve
    chk = []
    for kind in ("plateau", "logspace", "ramp"):
        sv = sv_of(kind, 512, 1e-2)
        s = sv / sv.max()
        K = 1.0 / (s[:, None] + s[None, :]) ** 2
        T = (2.0 / 512) * K
        mu_dense = float(np.linalg.eigvalsh((T + T.T) / 2.0)[-1])
        A = float(K.mean())
        _, mu_it, _ = pair_quantities(sv)
        chk.append(dict(family=kind, mu_dense=mu_dense, mu_iter=mu_it,
                        rel=(mu_it - mu_dense) / mu_dense))
        print(f"  dense eigensolve vs 400 power steps, {kind:>9}: mu {mu_dense:.6g} vs {mu_it:.6g}"
              f"  ({(mu_it / mu_dense - 1) * 100:+.4f}%)")
    R["a_mu_check"] = chk
    save()


# ------------------------------------------------------------------ [B]
def sectionB():
    print("\n" + "=" * 120)
    print("[B] Two closed forms")
    print("=" * 120)
    # (i) fixed-mass corner: g -> a^(-1/2)
    print("  (i) two atoms, mass a at ell = 1e-6 and 1-a at 1: prediction g = a^(-1/2)")
    print(f"  {'a':>5} {'g_inf':>7} {'a^-1/2':>7} {'ratio':>6} {'measured d=1024':>16}")
    rows = []
    for a in (0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
        d = 2048
        n2 = int(round(a * d))
        sv = np.concatenate([np.ones(d - n2), np.full(n2, 1e-6)])
        A, mu, g = pair_quantities(sv)
        pred = a ** -0.5
        dm = 1024
        n2m = int(round(a * dm))
        svm = np.concatenate([np.ones(dm - n2m), np.full(n2m, 1e-6)])
        gm, lo, hi = g_measured(svm, seeds=(0, 1, 2, 3))
        rows.append(dict(a=a, g_inf=g, pred=pred, ratio=g / pred, measured=gm, lo=lo, hi=hi,
                         meas_over_pred=gm / pred,
                         mass2eps=float((sv <= 2e-6).mean())))
        print(f"  {a:5.2f} {g:7.3f} {pred:7.3f} {g / pred:6.3f} {gm:16.3f} {gm / pred:14.3f}")
    R["b_mass_law"] = rows
    # the plateau family is the a = 1/2 case
    sv = np.concatenate([np.ones(1024), np.full(1024, 1e-8)])
    A, mu, g = pair_quantities(sv)
    print(f"\n  the shipped two-plateau family is a = 1/2: g = {g:.4f} against sqrt2 = "
          f"{np.sqrt(2):.4f} ({(g / np.sqrt(2) - 1) * 100:+.2f}%)")
    R["b_plateau"] = dict(g=g, sqrt2=float(np.sqrt(2)))

    # (ii) log-uniform: J and lam of the elementary kernel
    print("\n  (ii) log-uniform on [ell,1]: A = J(L)/(ell^2 L^2), mu = 2 lam(L)/(ell^2 L)")
    from numpy.polynomial.legendre import leggauss

    def J_and_lam(L, n=900):
        x, w = leggauss(n)
        a = 0.5 * L * (x + 1.0)
        w = 0.5 * L * w
        A, B = np.meshgrid(a, a, indexing="ij")
        K = 1.0 / (np.exp(A) + np.exp(B)) ** 2
        M = np.sqrt(w)[:, None] * K * np.sqrt(w)[None, :]
        return float(w @ K @ w), float(np.linalg.eigvalsh(M)[-1])

    print(f"  {'L':>8} {'J(L)':>9} {'lam(L)':>10} {'g^2=lam L/J':>13} {'0.594 L':>9}"
          f" {'g_inf^2 (quad)':>15}")
    jl = []
    for L in (2.302585, 4.605170, 6.907755, 9.210340, 13.815511):
        J, lam = J_and_lam(L)
        ell = np.exp(-L)
        g_quad = pair_quantities(sv_of("logspace", 2048, ell))[2]
        jl.append(dict(L=L, J=J, lam=lam, g2=lam * L / J, g2_quad=g_quad ** 2))
        print(f"  {L:8.4f} {J:9.6f} {lam:10.6f} {lam * L / J:13.4f} {0.5940 * L:9.4f}"
              f" {g_quad ** 2:15.4f}")
    lam_inf = jl[-1]["lam"]
    coef = lam_inf / J_INF
    print(f"\n  J(inf) = ln2 - 1/2 = {J_INF:.6f} (closed form; quadrature gives {jl[-1]['J']:.6f})")
    print(f"  lam(inf) = {lam_inf:.5f};  coefficient lam/J = {coef:.4f}  =>  g ~ "
          f"{np.sqrt(coef):.4f} sqrt(ln(1/ell))")
    R["b_kernel"] = dict(J_inf=J_INF, J_quad=jl[-1]["J"], lam_inf=lam_inf, coef=coef,
                         sqrt_coef=float(np.sqrt(coef)), rows=jl)

    print(f"\n  the law against the quadrature and against the measured norm:")
    print(f"  {'ell':>7} {'L':>7} {'g_inf':>7} {'law':>7} {'err':>7} {'measured':>9} {'meas/law':>9}"
          f" {'meas/g_inf':>11}")
    rows = []
    for ell in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        d = 2048
        sv = sv_of("logspace", d, ell)
        A, mu, g = pair_quantities(sv)
        L = np.log(1.0 / ell)
        law = np.sqrt(coef * L)
        dm = 1024
        gm, lo, hi = g_measured(sv_of("logspace", dm, ell), seeds=(0, 1, 2, 3))
        gm_small, _, _ = g_measured(sv_of("logspace", 512, ell), seeds=(0, 1, 2, 3))
        rows.append(dict(ell=ell, L=L, g_inf=g, law=law, measured=gm, lo=lo, hi=hi,
                         measured_512=gm_small,
                         meas_over_law=gm / law, meas_over_ginf=gm / g))
        print(f"  {ell:7.0e} {L:7.2f} {g:7.3f} {law:7.3f} {(law / g - 1) * 100:+6.1f}% "
              f"{gm:9.3f} {gm / law:9.3f} {gm / g:11.3f}")
    R["b_loglaw"] = rows
    save()


# ------------------------------------------------------------------ [C]
def sectionC():
    print("\n" + "=" * 120)
    print("[C] What that does to the constant: C(rho) = 1.471 * 2sqrt2 * g(rho) * m")
    print("=" * 120)
    # (0) the cast factor is pilot 19's, quoted not re-derived
    src = _find("pilot19_results.json")
    if os.path.exists(src):
        with open(src) as f:
            p19 = json.load(f)
        b1 = p19.get("b1_mantissa", {})
        print(f"  (0) cast factor, pilot 19 (not re-derived here): measured "
              f"{b1.get('mant_median', float('nan')):.4f}, closed form "
              f"{b1.get('closed_form', float('nan')):.4f}")
        R["c_cast_factor"] = b1

    # (1) the CPU table of tab:floorconst (d = 512) and the T4 square cells
    cpu = {"logspace": 7.75, "two-plateau": 6.13, "gap": 6.40, "power": 7.74}
    g_at = {"logspace": [], "two-plateau": [], "gap": [], "power": []}
    for ell in (1e-2, 1e-3):
        g_at["logspace"].append(pair_quantities(sv_of("logspace", 2048, ell))[2])
        g_at["two-plateau"].append(pair_quantities(sv_of("plateau", 2048, ell))[2])
        g_at["gap"].append(pair_quantities(sv_of("gap", 2048, ell))[2])
        g_at["power"].append(pair_quantities(sv_of("power", 2048, ell))[2])
    print("\n  (1) floor constant at d = 512 (tab:floorconst), median over two ell:")
    print(f"  {'family':>11} {'C meas':>7} {'g_inf':>7} {'4.161 g':>8} {'implied m':>10}")
    tab = []
    for k in cpu:
        g = float(np.median(g_at[k]))
        base = MANT * TWO_SQ2 * g
        tab.append(dict(family=k, C_meas=cpu[k], g=g, base=base, m=cpu[k] / base))
        print(f"  {k:>11} {cpu[k]:7.2f} {g:7.3f} {base:8.2f} {cpu[k] / base:10.2f}")
    R["c_cpu_table"] = tab
    gs = {k: float(np.median(g_at[k])) for k in cpu}
    print(f"\n      the shape predicts logspace/two-plateau = {gs['logspace'] / gs['two-plateau']:.2f}"
          f"; measured {cpu['logspace'] / cpu['two-plateau']:.2f}")

    # (2) the T4 squares
    print("\n  (2) T4 replication, square cells at d = 1024 / 2048 / 4096 (ell = 1e-2, 1e-3):")
    t4 = {"two-plateau": [5.894, 6.028, 5.992], "logspace": [8.103, 8.143, 8.148]}
    g_lg = [pair_quantities(sv_of("logspace", 2048, e))[2] for e in (1e-2, 1e-3)]
    g_pl = [pair_quantities(sv_of("plateau", 2048, e))[2] for e in (1e-2, 1e-3)]
    g_lg_meas = [g_measured(sv_of("logspace", 1024, e))[0] for e in (1e-2, 1e-3)]
    g_pl_meas = [g_measured(sv_of("plateau", 1024, e))[0] for e in (1e-2, 1e-3)]
    print(f"      logspace  g_inf {g_lg[0]:.3f}/{g_lg[1]:.3f}   measured {g_lg_meas[0]:.3f}/{g_lg_meas[1]:.3f}"
          f"   C measured {np.mean(t4['logspace']):.2f}")
    print(f"      plateau   g_inf {g_pl[0]:.3f}/{g_pl[1]:.3f}   measured {g_pl_meas[0]:.3f}/{g_pl_meas[1]:.3f}"
          f"   C measured {np.mean(t4['two-plateau']):.2f}")
    for tag, gpair, C in (("two-plateau", g_pl_meas, np.mean(t4["two-plateau"])),
                          ("logspace", g_lg_meas, np.mean(t4["logspace"]))):
        for ell, g in zip((1e-2, 1e-3), gpair):
            print(f"      {tag:>11} ell={ell:g}: predicted C = {MANT * TWO_SQ2 * g:.2f}"
                  f" * m,  measured {C:.2f},  implied m = {C / (MANT * TWO_SQ2 * g):.2f}")
    R["c_t4"] = dict(
        logspace=dict(C=t4["logspace"], g_inf=g_lg, g_meas=g_lg_meas),
        plateau=dict(C=t4["two-plateau"], g_inf=g_pl, g_meas=g_pl_meas),
        ratio_meas=float(np.mean(t4["logspace"]) / np.mean(t4["two-plateau"])),
        ratio_g=float(np.median(g_lg_meas) / np.median(g_pl_meas)),
        ratio_g_inf=float(np.median(g_lg) / np.median(g_pl)))
    print(f"\n      measured logspace/plateau = {np.mean(t4['logspace']) / np.mean(t4['two-plateau']):.2f};"
          f"  shape predicts {np.median(g_lg_meas) / np.median(g_pl_meas):.2f} from the measured g"
          f" and {np.median(g_lg) / np.median(g_pl):.2f} from the integral")
    save()


# ------------------------------------------------------------------ [D]
def sectionD():
    print("\n" + "=" * 120)
    print("[D] The boundary: what is left over")
    print("=" * 120)
    print("  (i) the local blank of the profile edge on log-uniform spectra")
    print(f"  {'d':>6} {'g_inf':>7} {'measured':>9} {'ratio':>7} {'seeds':>18}")
    rows = []
    d_max = int(os.environ.get("SFQ_MAXD", "4096"))   # 1024 reproduces everything but the
    d_list = tuple(d for d in (512, 1024, 2048, 4096) if d <= d_max)  # d = 4096 saturation row
    for d in d_list:
        sv = sv_of("logspace", d, 1e-2)
        A, mu, g = pair_quantities(sv)
        sd = (0, 1, 2, 3, 4, 5)
        gm, lo, hi = g_measured(sv, seeds=sd, iters=250,
                                dtype=np.float32 if d >= 4096 else np.float64)
        rows.append(dict(d=d, g_inf=g, measured=gm, lo=lo, hi=hi, ratio=gm / g))
        print(f"  {d:6d} {g:7.3f} {gm:9.3f} {gm / g:7.3f}   [{lo:.3f}, {hi:.3f}]")
    R["d_local_blank"] = rows

    print("\n  (ii) the loop's residual multiplicity on pilot 22's sixteen per-injection cells")
    src = _find("pilot26_results.json")
    if os.path.exists(src):
        with open(src) as f:
            p26 = json.load(f)
        rows = p26.get("c_rows", [])
        per = {}
        for r in rows:
            per.setdefault((r["family"], r["ell"]), []).append(r["m"])
        print(f"  {'family':>9} {'ell':>7} {'m median':>9} {'g_inf':>7} {'g_eff':>7}")
        for (fam, ell), ms in sorted(per.items()):
            gg = [r["g_inf"] for r in rows if r["family"] == fam and r["ell"] == ell]
            ge = [r["g_eff"] for r in rows if r["family"] == fam and r["ell"] == ell]
            print(f"  {fam:>9} {ell:7g} {np.median(ms):9.3f} {np.median(gg):7.3f} {np.median(ge):7.3f}")
        allm = [r["m"] for r in rows]
        print(f"      m over 16 cells: median {np.median(allm):.3f}, range {min(allm):.2f}-{max(allm):.2f}")
        R["d_m"] = dict(median=float(np.median(allm)), lo=float(min(allm)), hi=float(max(allm)),
                        by_cell=[(f, e, float(np.median(v))) for (f, e), v in sorted(per.items())])
    save()


def sectionE():
    """Real Muon momenta from pilot 21: what g a trained model's spectrum actually has."""
    print("\n" + "=" * 120)
    print("[E] g on real Muon momenta (pilot 21: W0 128x64, W1-W3 128x128, 20 snapshots each)")
    print("=" * 120)
    src = _find("pilot21_momenta.npz")
    if not os.path.exists(src):
        print("  pilot21_momenta.npz missing")
        return
    z = np.load(src)
    rows = []
    floors = (1e-8, 1e-6, 1e-4)
    for key in ("W0", "W1", "W2", "W3"):
        blob = z[key]
        for i in range(blob.shape[0]):
            sv = np.linalg.svd(blob[i].astype(np.float64), compute_uv=False)
            sv = sv / sv[0]
            d = sv.size
            if d < 64:
                continue
            nzero = int((sv <= 0).sum())
            out = dict(key=key, idx=i, d=d, n_exact_zero=nzero)
            for tag, fl in zip(("1e-8", "1e-6", "1e-4"), floors):
                A, mu, g = pair_quantities(np.maximum(sv, fl), iters=300)
                out["g_" + tag] = g
            rows.append(out)
    print(f"  {'matrix':>7} {'n':>4} {'d':>5} {'zeros':>6} {'g@1e-8':>8} {'g@1e-6':>8}"
          f" {'g@1e-4':>8} {'mass<=2e-4':>11}")
    for key in ("W0", "W1", "W2", "W3"):
        sub = [r for r in rows if r["key"] == key]
        if not sub:
            continue
        f = lambda k: np.median([r[k] for r in sub])
        print(f"  {key:>7} {len(sub):4d} {sub[0]['d']:5d} {f('n_exact_zero'):6.0f}"
              f" {f('g_1e-8'):8.3f} {f('g_1e-6'):8.3f} {f('g_1e-4'):8.3f}"
              f" {np.median([float(r['d'] and (r['n_exact_zero'] / r['d'])) for r in sub]):11.2f}")
    g1 = np.array([r["g_1e-8"] for r in rows])
    g3 = np.array([r["g_1e-4"] for r in rows])
    print(f"  all {len(rows)}: g@1e-8 median {np.median(g1):.2f} [{g1.min():.2f}, {g1.max():.2f}];"
          f"  g@1e-4 median {np.median(g3):.2f} [{g3.min():.2f}, {g3.max():.2f}]")
    print("  (the shape functional is unbounded on a spectrum with exact zeros; the value is set by")
    print("   the floor that stands in for ell, i.e. by the mass parked on it)")
    R["e_real"] = dict(rows=rows, floors=list(floors),
                       median_1e8=float(np.median(g1)), median_1e4=float(np.median(g3)))
    save()


# ------------------------------------------------------------------ [F]
def cast_p(X, p):
    """Round to p bits of mantissa (round to nearest), the storage model of the kernel."""
    m, e = np.frexp(X)
    step = 2.0 ** -(p - 1)                      # spacing of the [1,2) mantissa
    m2 = m * 2.0
    q = np.round(m2 / step) * step
    return np.ldexp(q / 2.0, e)


def response_norm(E, D):
    """||skew(E) o D||_2 by dense eigensolve (small d only)."""
    M = D * E
    M -= D * E.T
    return float(np.linalg.norm(M, 2))


def sectionF():
    """The second profile: a cast error is not exchangeable, and on real spectra that matters."""
    print("\n" + "=" * 120)
    print("[F] The second profile: the response of an actual p-bit cast against a matched-rms Gaussian")
    print("    R = ||skew(E) o D||_2, D = 1/(sigma_i + sigma_j), X0 = M/||M||_2, p = 8")
    print("=" * 120)
    rs = np.random.RandomState(11)

    def one(X0, sv, tag):
        s = sv / sv.max()
        d = s.size
        D = 1.0 / (s[:, None] + s[None, :])
        scale = float(np.linalg.norm(D, "fro") / np.sqrt(d))
        E = cast_p(X0, 8) - X0
        rho = float(np.sqrt((E ** 2).mean()))
        G = rs.randn(d, d)
        G *= rho / np.sqrt((G ** 2).mean())
        ra = response_norm(E, D)
        rg = response_norm(G, D)
        A, mu, g = pair_quantities(s, iters=300)
        pred_gauss = TWO_SQ2 * rho * scale
        pred = TWO_SQ2 * g * rho * scale
        return dict(tag=tag, d=d, rho=rho, actual=ra, gauss=rg, ratio=ra / rg,
                    g=g, pred_gauss=TWO_SQ2 * rho * scale, pred_shape=pred,
                    g_eff=ra / pred_gauss, g_eff_over_g=ra / pred_gauss / g)

    print(f"  {'cell':>26} {'d':>4} {'rms(E)':>9} {'R actual':>10} {'R gauss':>9} {'ratio':>7}"
          f" {'g(rho)':>7} {'g_eff':>7} {'g_eff/g':>8}")
    rows = []
    for kind in ("plateau", "logspace", "power"):
        for d in (128,):
            sv = sv_of(kind, d, 1e-2)
            Q = np.linalg.qr(np.random.RandomState(5).randn(d, d))[0]
            Rq = np.linalg.qr(np.random.RandomState(6).randn(d, d))[0]
            X0 = (Q * sv) @ Rq.T
            X0 /= np.linalg.norm(X0, 2)
            sv2 = np.linalg.svd(X0, compute_uv=False)
            r = one(X0, sv2, f"synth {kind}")
            rows.append(r)
            print(f"  {r['tag']:>26} {r['d']:4d} {r['rho']:9.5f} {r['actual']:10.5f}"
                  f" {r['gauss']:9.5f} {r['ratio']:7.3f} {r['g']:7.3f}"
                  f" {r['g_eff']:7.3f} {r['g_eff_over_g']:8.3f}")
    src = _find("pilot21_momenta.npz")
    if os.path.exists(src):
        z = np.load(src)
        for key in ("W1", "W3"):
            blob = z[key]
            sub = []
            for i in range(0, blob.shape[0], 4):
                M = blob[i].astype(np.float64)
                X0 = M / np.linalg.norm(M, 2)
                sv2 = np.linalg.svd(X0, compute_uv=False)
                sub.append(one(X0, sv2, f"real {key}[{i}]"))
            rows.extend(sub)
            print(f"  {('real ' + key):>26} {sub[0]['d']:4d} {np.median([r['rho'] for r in sub]):9.5f}"
                  f" {np.median([r['actual'] for r in sub]):10.5f}"
                  f" {np.median([r['gauss'] for r in sub]):9.5f}"
                  f" {np.median([r['ratio'] for r in sub]):7.3f}"
                  f" {np.median([r['g'] for r in sub]):7.3f}"
                  f" {np.median([r['g_eff'] for r in sub]):7.3f}"
                  f" {np.median([r['g_eff_over_g'] for r in sub]):8.3f}")
    R["f_profile"] = rows
    syn = [r["ratio"] for r in rows if r["tag"].startswith("synth")]
    rea = [r["ratio"] for r in rows if r["tag"].startswith("real")]
    print(f"\n  actual/matched-Gaussian response: synthetic {min(syn):.2f}-{max(syn):.2f} (median"
          f" {np.median(syn):.2f}); real momenta {min(rea):.2f}-{max(rea):.2f} (median"
          f" {np.median(rea):.2f})")
    R["f_summary"] = dict(synth_median=float(np.median(syn)), real_median=float(np.median(rea)),
                          real_lo=float(min(rea)), real_hi=float(max(rea)))
    save()


SECTIONS = dict(A=sectionA, B=sectionB, C=sectionC, D=sectionD, E=sectionE, F=sectionF)


def main(argv=None):
    """python3 spectral_factor_check.py [A B C ...]  -- no argument runs every section.

    Sections merge into the same JSON, so a section can be re-run on its own.  They are also
    run separately when the sandbox reclaims a long process (this happens on the shared host
    around the third dense 2048-cell operator; nothing in the run changes because of it).
    """
    import sys
    np.random.seed(0)
    if os.path.exists(OUT):
        with open(OUT) as f:
            R.update(json.load(f))
    want = [a.upper() for a in (argv if argv is not None else __import__("sys").argv[1:])] or list(SECTIONS)
    for tag in want:
        SECTIONS[tag]()
        save()
        print(f"[{tag}] saved")
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
