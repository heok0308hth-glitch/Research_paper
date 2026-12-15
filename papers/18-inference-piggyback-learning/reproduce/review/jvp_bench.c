/* jvp_bench.c - forward-mode (JVP) ghost branch against the paper's fused
 * finite-difference ghost branch, inside the paper's own benchmark harness
 * (bench_base.c is reproduce/fused_bench.c with main renamed).
 *
 * jvp path: the same single stream over W and the same per-column products
 *   qd_j = q_j . W_v, vd_j = v_j . W_v; per token the main row's online LSE
 *   (the user's answer, two exps per element exactly as infer_only), and the
 *   2k accumulators  sum_v e^{z_tv - m_t} qd_j , sum_v e^{z_tv - m_t} vd_j,
 *   rescaled only when the running max moves.  No exponential per probe.
 * output: D_j = (1/T) sum_t a_j[t] (E_p[qd_j] - qd_j[y_t]) + b_j[t] (E_p[vd_j] - vd_j[y_t])
 *   = the exact derivative of the probe's loss along its direction, i.e. the
 *   eps -> 0 limit of (L+ - L-)/(2 eps) / eps-normalised.
 * build: gcc -O3 -march=native [-DFASTEXP] jvp_bench.c -o jvp_bench -lm
 */
#include "bench_base.c"

static double acc_q[TMAX][KMAX], acc_v[TMAX][KMAX];
static real tq[TMAX][KMAX], tv[TMAX][KMAX];

static double jvp_kernel(const Prob *p, double *D_out)
{
    const int d = p->d, V = p->V, T = p->T, k = p->k;
    real mx0[TMAX], tg0[TMAX];
    double se0[TMAX];
    real qd[KMAX], vd[KMAX];
    memset(acc_q, 0, sizeof(acc_q));
    memset(acc_v, 0, sizeof(acc_v));
    for (int t = 0; t < T; t++) { mx0[t] = -INFINITY; se0[t] = 0.0; tg0[t] = 0.f; }
    for (int v = 0; v < V; v++) {
        const real *wv = p->W + (size_t)v * d;
        for (int j = 0; j < k; j++) {
            qd[j] = dot(p->qw + (size_t)j * d, wv, d);
            vd[j] = dot(p->vw + (size_t)j * d, wv, d);
        }
        for (int t = 0; t < T; t++) {
            const real *ht = p->h + (size_t)t * d;
            real s0 = dot(ht, wv, d);
            double *aq = acc_q[t], *av = acc_v[t];
            if (s0 > mx0[t]) {                       /* running max moves: rescale */
                double r = (double)xexp(mx0[t] - s0);
                se0[t] *= r;
                for (int j = 0; j < k; j++) { aq[j] *= r; av[j] *= r; }
                mx0[t] = s0;
            }
            double e = (double)xexp(s0 - mx0[t]);
            se0[t] += e;
            for (int j = 0; j < k; j++) { aq[j] += e * qd[j]; av[j] += e * vd[j]; }
            if (v == p->y[t]) {
                tg0[t] = s0;
                for (int j = 0; j < k; j++) { tq[t][j] = qd[j]; tv[t][j] = vd[j]; }
            }
        }
    }
    double tot = 0.0;
    for (int t = 0; t < T; t++) tot += (double)mx0[t] + log(se0[t]) - (double)tg0[t];
    for (int j = 0; j < k; j++) {
        double D = 0.0;
        for (int t = 0; t < T; t++) {
            const real *ab = p->ab + (size_t)t * KMAX;
            D += ab[j] * (acc_q[t][j] / se0[t] - tq[t][j]) + ab[KMAX + j] * (acc_v[t][j] / se0[t] - tv[t][j]);
        }
        D_out[j] = D / T;
    }
    return tot / T;
}

int main(int argc, char **argv)
{
    int reps = argc > 1 ? atoi(argv[1]) : 2;
    const char *json = argc > 2 ? argv[2] : NULL;
#ifdef FASTEXP
    const char *mode = "fastexp";
#else
    const char *mode = "libm";
#endif
    static const int cfg[][4] = {   /* d, V, T, k */
        {512, 32000, 32, 32}, {896, 32000, 64, 32}, {896, 32000, 256, 32},
        {896, 32000, 256, 64}, {896, 151936, 128, 32}};
    const int nc = sizeof(cfg) / sizeof(cfg[0]);
    FILE *f = json ? fopen(json, "w") : NULL;
    if (f) fprintf(f, "{\"exp_mode\":\"%s\",\"rows\":[\n", mode);
    printf("exp=%s  d V T k | inf_ms fd_fused_ms jvp_ms | fd/inf jvp/inf | max|D_jvp - D_fd|/max|D|  (eps=1e-2)\n", mode);
    for (int c = 0; c < nc; c++) {
        Prob p;
        int d = cfg[c][0], V = cfg[c][1], T = cfg[c][2], k = cfg[c][3];
        p.d = d; p.V = V; p.T = T; p.k = k; p.eps = 1e-2f;
        p.W = malloc(sizeof(real) * (size_t)V * d);
        p.h = malloc(sizeof(real) * (size_t)T * d);
        p.qw = malloc(sizeof(real) * (size_t)k * d);
        p.vw = malloc(sizeof(real) * (size_t)k * d);
        p.ab = calloc((size_t)T * 2 * KMAX, sizeof(real));
        p.y = malloc(sizeof(int) * T);
        for (size_t i = 0; i < (size_t)V * d; i++) p.W[i] = (real)(0.02 * nrand());
        for (size_t i = 0; i < (size_t)T * d; i++) p.h[i] = nrand();
        for (size_t i = 0; i < (size_t)k * d; i++) { p.qw[i] = (real)(0.05 * nrand()); p.vw[i] = (real)(0.05 * nrand()); }
        for (int t = 0; t < T; t++)
            for (int j = 0; j < k; j++) {
                p.ab[(size_t)t * KMAX + j] = nrand();
                p.ab[(size_t)t * KMAX + KMAX + j] = nrand();
            }
        for (int t = 0; t < T; t++) p.y[t] = (int)(xs64() % (uint64_t)V);
        real *gh = malloc(sizeof(real) * 2 * k);
        double *D = malloc(sizeof(double) * k);
        double best[3] = {1e30, 1e30, 1e30};
        volatile double sink = 0.0;
        for (int rep = 0; rep < reps; rep++) {
            double t0 = now_ms(); sink += infer_only(&p);
            double t1 = now_ms(); sink += fused_kernel(&p, gh);
            double t2 = now_ms(); sink += jvp_kernel(&p, D);
            double t3 = now_ms();
            if (t1 - t0 < best[0]) best[0] = t1 - t0;
            if (t2 - t1 < best[1]) best[1] = t2 - t1;
            if (t3 - t2 < best[2]) best[2] = t3 - t2;
        }
        /* agreement: (L+ - L-)/(2 eps) from the FD kernel vs D_j/eps-free JVP.
           The FD kernel perturbs by eps*(a qd + b vd), so its slope per unit eps is D_j. */
        double maxdiff = 0.0, maxD = 0.0;
        for (int j = 0; j < k; j++) {
            double fd = ((double)gh[j] - (double)gh[k + j]) / (2.0 * p.eps);
            maxdiff = fmax(maxdiff, fabs(fd - D[j]));
            maxD = fmax(maxD, fabs(D[j]));
        }
        printf("%4d %6d %3d %2d | %8.1f %9.1f %8.1f | %5.2f %5.2f | %.2e\n", d, V, T, k,
               best[0], best[1], best[2], best[1] / best[0], best[2] / best[0], maxdiff / maxD);
        fflush(stdout);
        if (f) fprintf(f, "%s{\"d\":%d,\"V\":%d,\"T\":%d,\"k\":%d,\"inf_ms\":%.2f,\"fd_ms\":%.2f,\"jvp_ms\":%.2f,"
                          "\"fd_over_inf\":%.4f,\"jvp_over_inf\":%.4f,\"rel_diff_fd_vs_jvp\":%.3e}",
                       c ? ",\n" : "", d, V, T, k, best[0], best[1], best[2], best[1] / best[0], best[2] / best[0], maxdiff / maxD);
        if (sink > 1e300) printf(" ");
        free(gh); free(D); free(p.W); free(p.h); free(p.qw); free(p.vw); free(p.ab); free(p.y);
    }
    if (f) { fprintf(f, "\n]}\n"); fclose(f); }
    return 0;
}
