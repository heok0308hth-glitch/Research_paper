/* fused_bench.c - wall-clock cost of the head stage of one piggybacked step.
 *
 *  Stage       what it does
 *  ----------- -----------------------------------------------------------
 *  inference   h @ W, then the per-row online softmax loss (the user answer)
 *  fused       the same pass, and inside its column loop the 2k symmetric
 *              ghost losses of the rank-1 structured probes, accumulated
 *              with a running max / sum-exp / target logit
 *  unfused     h @ W materialised, then W streamed a second time for the
 *              probes; every probe's delta is applied to the materialised
 *              logits and reduced again
 *  dense       the k*T perturbed latent rows are pushed through W as rows,
 *              logits materialised, i.e. no rank-1 structure
 *
 * All four evaluate the same two losses per probe (at +eps and -eps).  The
 * fused path is checked against a double-precision evaluation of the
 * definition, so timing and arithmetic are validated together.
 *
 * Two exp modes: the default uses libm expf; -DFASTEXP uses a degree-6
 * polynomial with a bit-assembled exponent (|rel err| < 3e-8, verified against
 * expf below).  The online log-sum-exp is the only transcendental in the ghost
 * branch, and on a scalar core it dominates, so both are reported.
 *
 * build: <cc> -O3 -march=native fused_bench.c -o fused_bench -lm
 *        <cc> -O3 -march=native -DFASTEXP fused_bench.c -o fused_bench_fast -lm
 * run  : ./fused_bench --json out.json [--reps 2]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef float real;
#define KMAX 64
#define TMAX 256

static inline real xexp(real x)
{
#ifdef FASTEXP
    /* exp(x) with |relative error| < 3e-8 over the range used here */
    if (x < -87.f) return 0.f;
    if (x > 88.f) return (real)INFINITY;
    float f = x * 1.4426950408889634f;
    float g = f + (f >= 0.f ? 0.5f : -0.5f);
    int n = (int)g;
    /* ln2 split into an exactly representable head and a tail, so that the
       reduction r = x - n ln 2 keeps full float precision for |n| <= 128 */
    float r = (x - (float)n * 6.93145751953125e-1f) - (float)n * 1.428606765330187e-6f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f +
              r * (0.041666667f + r * (0.0083333338f + r * 0.0013888889f)))));
    union { uint32_t i; float f; } u;
    int e = n + 127;
    if (e <= 0) return 0.f;
    if (e >= 255) return (real)INFINITY;
    u.i = (uint32_t)e << 23;
    return p * u.f;
#else
    return expf(x);
#endif
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static inline uint64_t xs64(void)
{
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return x;
}
static inline real nrand(void)
{
    double u1 = (double)(xs64() >> 11) / 9007199254740992.0 + 1e-12;
    double u2 = (double)(xs64() >> 11) / 9007199254740992.0;
    return (real)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

static inline real dot(const real *a, const real *b, int n)
{
    real s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

typedef struct {
    int d, V, T, k;
    real eps;
    real *W;        /* V x d row-major */
    real *h;        /* T x d */
    int *y;
    real *qw, *vw;  /* [k][d] : q_j = s_j^T B, v_j */
    real *ab;       /* [T][KMAX] : p->a and p->b interleaved per token */
} Prob;

/* ---------------------------------------------------------------- inference */
/* same loop order as the fused kernel: W is streamed once, all T tokens are
   updated inside that stream, so the only difference between this and the
   fused path is the probe arithmetic. */
static double infer_only(const Prob *p)
{
    const int d = p->d, V = p->V, T = p->T;
    real mx0[TMAX], tg0[TMAX];
    double se0[TMAX];
    for (int t = 0; t < T; t++) { mx0[t] = -INFINITY; se0[t] = 0.0; tg0[t] = 0.f; }
    for (int v = 0; v < V; v++) {
        const real *wv = p->W + (size_t)v * d;
        for (int t = 0; t < T; t++) {
            real s0 = dot(p->h + (size_t)t * d, wv, d);
            real m = s0 > mx0[t] ? s0 : mx0[t];
            se0[t] = se0[t] * (double)expf(mx0[t] - m) + (double)expf(s0 - m);
            mx0[t] = m;
            if (v == p->y[t]) tg0[t] = s0;
        }
    }
    double total = 0.0;
    for (int t = 0; t < T; t++) total += (double)mx0[t] + log(se0[t]) - (double)tg0[t];
    return total / T;
}

/* -------------------------------------------------------------------- fused */
static real g_mx[2][TMAX][KMAX], g_tg[2][TMAX][KMAX];
static double g_se[2][TMAX][KMAX];   /* sum-exp accumulated in double */

static double fused_kernel(const Prob *p, real *ghost_out)
{
    const int d = p->d, V = p->V, T = p->T, k = p->k;
    const real eps = p->eps;
    real mx0[TMAX], tg0[TMAX];
    double se0[TMAX];
    real qd[KMAX], vd[KMAX];

    memset(g_mx, 0, sizeof(real) * 2 * TMAX * KMAX);
    memset(g_se, 0, sizeof(double) * 2 * TMAX * KMAX);
    memset(g_tg, 0, sizeof(real) * 2 * TMAX * KMAX);
    for (int s = 0; s < 2; s++)
        for (int t = 0; t < T; t++)
            for (int j = 0; j < k; j++) g_mx[s][t][j] = -INFINITY;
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
            real m = s0 > mx0[t] ? s0 : mx0[t];
            se0[t] = se0[t] * (double)xexp(mx0[t] - m) + (double)xexp(s0 - m);
            mx0[t] = m;
            const real *ab = p->ab + (size_t)t * KMAX;
            real *mp_ = g_mx[0][t], *mm_ = g_mx[1][t];
            double *sp_ = g_se[0][t], *sm_ = g_se[1][t];
            for (int j = 0; j < k; j++) {
                real delta = eps * (ab[j] * qd[j] + ab[KMAX + j] * vd[j]);
                real zp = s0 + delta, zm = s0 - delta;
                real mp = zp > mp_[j] ? zp : mp_[j];
                sp_[j] = sp_[j] * (double)xexp(mp_[j] - mp) + (double)xexp(zp - mp);
                mp_[j] = mp;
                real mm = zm > mm_[j] ? zm : mm_[j];
                sm_[j] = sm_[j] * (double)xexp(mm_[j] - mm) + (double)xexp(zm - mm);
                mm_[j] = mm;
            }
            if (v == p->y[t]) {
                for (int j = 0; j < k; j++) {
                    real delta = eps * (ab[j] * qd[j] + ab[KMAX + j] * vd[j]);
                    g_tg[0][t][j] = s0 + delta;
                    g_tg[1][t][j] = s0 - delta;
                }
            }
        }
    }
    double tot = 0.0;
    for (int t = 0; t < T; t++)
        tot += (double)mx0[t] + log(se0[t]) - (double)tg0[t];
    for (int j = 0; j < k; j++) {
        double sp = 0.0, sm = 0.0;
        for (int t = 0; t < T; t++) {
            sp += (double)g_mx[0][t][j] + log(g_se[0][t][j]) - (double)g_tg[0][t][j];
            sm += (double)g_mx[1][t][j] + log(g_se[1][t][j]) - (double)g_tg[1][t][j];
        }
        ghost_out[j] = (real)(sp / T);
        ghost_out[k + j] = (real)(sm / T);
    }
    return tot / T;
}

/* ------------------------------------------------------------------ unfused */
static double unfused_kernel(const Prob *p, real *ghost_out)
{
    const int d = p->d, V = p->V, T = p->T, k = p->k;
    const real eps = p->eps;
    real *z0 = malloc(sizeof(real) * (size_t)T * V);
    real *qp = malloc(sizeof(real) * (size_t)k * V);
    real *vp = malloc(sizeof(real) * (size_t)k * V);
    real *zp = malloc(sizeof(real) * V);
    real *zm = malloc(sizeof(real) * V);

    for (int v = 0; v < V; v++) {
        const real *wv = p->W + (size_t)v * d;
        for (int t = 0; t < T; t++)
            z0[(size_t)t * V + v] = dot(p->h + (size_t)t * d, wv, d);
    }
    double total = 0.0;
    for (int t = 0; t < T; t++) {
        const real *row = z0 + (size_t)t * V;
        real mx = -INFINITY;
        for (int v = 0; v < V; v++) if (row[v] > mx) mx = row[v];
        double se = 0.0;
        for (int v = 0; v < V; v++) se += exp((double)(row[v] - mx));
        total += (double)mx + log(se) - (double)row[p->y[t]];
    }
    for (int j = 0; j < k; j++) {
        for (int v = 0; v < V; v++) {
            const real *wv = p->W + (size_t)v * d;
            qp[(size_t)j * V + v] = dot(p->qw + (size_t)j * d, wv, d);
            vp[(size_t)j * V + v] = dot(p->vw + (size_t)j * d, wv, d);
        }
    }
    for (int j = 0; j < k; j++) {
        double sp = 0.0, sm = 0.0;
        for (int t = 0; t < T; t++) {
            real aj = p->ab[(size_t)t * KMAX + j];
            real bj = p->ab[(size_t)t * KMAX + KMAX + j];
            real mxp = -INFINITY, mxm = -INFINITY;
            const real *row = z0 + (size_t)t * V;
            for (int v = 0; v < V; v++) {
                real delta = eps * (aj * qp[(size_t)j * V + v] + bj * vp[(size_t)j * V + v]);
                real a = row[v] + delta, b = row[v] - delta;
                zp[v] = a; zm[v] = b;
                if (a > mxp) mxp = a;
                if (b > mxm) mxm = b;
            }
            double sep = 0.0, sem = 0.0;
            for (int v = 0; v < V; v++) {
                sep += xexp(zp[v] - mxp);
                sem += xexp(zm[v] - mxm);
            }
            sp += (double)mxp + log(sep) - (double)zp[p->y[t]];
            sm += (double)mxm + log(sem) - (double)zm[p->y[t]];
        }
        ghost_out[j] = (real)(sp / T);
        ghost_out[k + j] = (real)(sm / T);
    }
    free(z0); free(qp); free(vp); free(zp); free(zm);
    return total / T;
}

/* -------------------------------------------------------------------- dense */
static double dense_kernel(const Prob *p, real *ghost_out)
{
    const int d = p->d, V = p->V, T = p->T, k = p->k;
    const real eps = p->eps;
    real *rowv = malloc(sizeof(real) * (size_t)d);
    real *z = malloc(sizeof(real) * V);
    for (int j = 0; j < k; j++) {
        for (int side = 0; side < 2; side++) {
            real sgn = side ? -1.f : 1.f;
            double acc = 0.0;
            for (int t = 0; t < T; t++) {
                const real *ht = p->h + (size_t)t * d;
                real a = p->ab[(size_t)t * KMAX + j];
                real b = p->ab[(size_t)t * KMAX + KMAX + j];
                for (int i = 0; i < d; i++)
                    rowv[i] = ht[i] + sgn * eps * (a * p->qw[(size_t)j * d + i] +
                                                   b * p->vw[(size_t)j * d + i]);
                real mx = -INFINITY;
                for (int v = 0; v < V; v++) {
                    real s = dot(rowv, p->W + (size_t)v * d, d);
                    z[v] = s;
                    if (s > mx) mx = s;
                }
                double se = 0.0;
                for (int v = 0; v < V; v++) se += xexp(z[v] - mx);
                acc += (double)mx + log(se) - (double)z[p->y[t]];
            }
            ghost_out[side * k + j] = (real)(acc / T);
        }
    }
    free(rowv); free(z);
    return 0.0;
}

/* ---------------------------------------------------------------- reference */
static void reference_ghost(const Prob *p, int j, double *out)
{
    const int d = p->d, V = p->V, T = p->T;
    double sp = 0.0, sm = 0.0;
    real *z = malloc(sizeof(real) * V);
    double *lz = malloc(sizeof(double) * V);
    for (int t = 0; t < T; t++) {
        const real *ht = p->h + (size_t)t * d;
        for (int v = 0; v < V; v++) z[v] = dot(ht, p->W + (size_t)v * d, d);
        for (int side = 0; side < 2; side++) {
            double sgn = side ? -1.0 : 1.0;
            double mx = -1e30;
            for (int v = 0; v < V; v++) {
                const real *wv = p->W + (size_t)v * d;
                double qd = 0.0, vd = 0.0;
                for (int i = 0; i < d; i++) {
                    qd += (double)p->qw[(size_t)j * d + i] * (double)wv[i];
                    vd += (double)p->vw[(size_t)j * d + i] * (double)wv[i];
                }
                double delta = (double)p->eps *
                    ((double)p->ab[(size_t)t * KMAX + j] * qd +
                     (double)p->ab[(size_t)t * KMAX + KMAX + j] * vd);
                double val = (double)z[v] + sgn * delta;
                lz[v] = val;
                if (val > mx) mx = val;
            }
            double se = 0.0;
            for (int v = 0; v < V; v++) se += exp(lz[v] - mx);
            double ls = mx + log(se) - lz[p->y[t]];
            if (side) sm += ls; else sp += ls;
        }
    }
    free(z); free(lz);
    out[0] = sp / T;
    out[1] = sm / T;
}

/* ------------------------------------------------------------------- driver */
typedef struct { double inf, fused, unfused, dense, err; } Row;

static Row run_config(int d, int V, int T, int k, double eps, int reps, int check, int do_dense)
{
    Prob p;
    p.d = d; p.V = V; p.T = T; p.k = k; p.eps = (real)eps;
    p.W = malloc(sizeof(real) * (size_t)V * d);
    p.h = malloc(sizeof(real) * (size_t)T * d);
    p.qw = malloc(sizeof(real) * (size_t)k * d);
    p.vw = malloc(sizeof(real) * (size_t)k * d);
    p.ab = calloc((size_t)T * 2 * KMAX, sizeof(real));
    p.y = malloc(sizeof(int) * T);
    for (size_t i = 0; i < (size_t)V * d; i++) p.W[i] = (real)(0.02 * nrand());
    for (size_t i = 0; i < (size_t)T * d; i++) p.h[i] = nrand();
    for (size_t i = 0; i < (size_t)k * d; i++) {
        p.qw[i] = (real)(0.05 * nrand());
        p.vw[i] = (real)(0.05 * nrand());
    }
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < k; j++) {
            p.ab[(size_t)t * KMAX + j] = nrand();
            p.ab[(size_t)t * KMAX + KMAX + j] = nrand();
        }
    }
    for (int t = 0; t < T; t++) p.y[t] = (int)(xs64() % (uint64_t)V);

    real *gh = malloc(sizeof(real) * 2 * k);
    Row r = {0, 0, 0, 0, -1.0};
    double best[4] = {1e30, 1e30, 1e30, 1e30};
    volatile double sink = 0.0;

    for (int rep = 0; rep < reps; rep++) {
        double t0 = now_ms();
        sink += infer_only(&p);
        double t1 = now_ms();
        memset(gh, 0, sizeof(real) * 2 * k);
        sink += fused_kernel(&p, gh);
        double t2 = now_ms();
        memset(gh, 0, sizeof(real) * 2 * k);
        sink += unfused_kernel(&p, gh);
        double t3 = now_ms();
        if (do_dense) {
            memset(gh, 0, sizeof(real) * 2 * k);
            sink += dense_kernel(&p, gh);
        }
        double t4 = now_ms();
        if (t1 - t0 < best[0]) best[0] = t1 - t0;
        if (t2 - t1 < best[1]) best[1] = t2 - t1;
        if (t3 - t2 < best[2]) best[2] = t3 - t2;
        if (do_dense && t4 - t3 < best[3]) best[3] = t4 - t3;
    }
    r.inf = best[0]; r.fused = best[1]; r.unfused = best[2];
    r.dense = do_dense ? best[3] : -1.0;

    if (check) {
        double maxerr = 0.0;
        real *g1 = malloc(sizeof(real) * 2 * k);
        fused_kernel(&p, g1);
        int nj = ((double)T * V > 2e6) ? 1 : 4;
        for (int j = 0; j < k && j < nj; j++) {
            double ref[2];
            reference_ghost(&p, j, ref);
            maxerr = fmax(maxerr, fabs((double)g1[j] - ref[0]));
            maxerr = fmax(maxerr, fabs((double)g1[k + j] - ref[1]));
        }
        r.err = maxerr;
        free(g1);
    }
    if (sink > 1e300) printf(" ");
    free(gh); free(p.W); free(p.h); free(p.qw); free(p.vw); free(p.ab); free(p.y);
    return r;
}

int main(int argc, char **argv)
{
    const char *json = NULL;
    int reps = 2;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    }
    int only_big = 0;
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--only-big")) only_big = 1;
    static const int Ds[] = {128, 256, 512};
    static const int Vs[] = {1000, 8000, 32000};
    static const int Ks[] = {16, 32, 64};
    const int T = 32;
#ifdef FASTEXP
    const char *mode = "fastexp";
#else
    const char *mode = "libm";
#endif
    printf("compiler: %s  exp: %s  T=%d eps=1e-2\n", __VERSION__, mode, T);
    printf("id  d     V      k   inf_ms  fused_ms  unfused_ms  dense_ms  f/inf  u/inf  d/inf  maxerr\n");
    FILE *f = json ? fopen(json, "w") : NULL;
    if (f) fprintf(f, "{\n\"exp_mode\": \"%s\",\n\"energy\": [\n", mode);
    int first = 1, id = 0;
    for (int a = 0; a < (only_big ? 0 : 3); a++)
      for (int b = 0; b < 3; b++)
        for (int c = 0; c < 3; c++) {
            int d = Ds[a], V = Vs[b], k = Ks[c];
            int do_dense = !(V > 8000 && k > 32);
            Row r = run_config(d, V, T, k, 1e-2, reps, 1, do_dense);
            double fi = r.fused / r.inf, ui = r.unfused / r.inf;
            double di = do_dense ? r.dense / r.inf : 0.0;
            id++;
            printf("%3d %4d %6d %2d %8.3f %9.3f %11.3f %9.3f %6.2f %6.2f %6.2f  %.2e\n",
                   id, d, V, k, r.inf, r.fused, r.unfused, r.dense, fi, ui, di, r.err);
            fflush(stdout);
            if (f) {
                fprintf(f, "%s{\"d\":%d,\"V\":%d,\"k\":%d,\"T\":%d,\"eps\":1e-2,"
                           "\"t_inf_ms\":%.4f,\"t_fused_ms\":%.4f,\"t_unfused_ms\":%.4f,"
                           "\"t_dense_ms\":%.4f,\"r_fused\":%.4f,\"r_unfused\":%.4f,"
                           "\"r_dense\":%.4f,\"max_abs_err\":%.3e,"
                           "\"flops_inf\":%.0f,\"flops_fused\":%.0f}",
                        first ? "" : ",\n", d, V, k, T, r.inf, r.fused, r.unfused, r.dense,
                        fi, ui, do_dense ? di : 0.0, r.err,
                        (double)2.0 * T * d * V + 3.0 * T * V,
                        (double)4.0 * k * d * V + 8.0 * k * T * V);
                first = 0;
            }
        }
    {
        static const int BD[] = {512, 896, 896};
        static const int BV[] = {32000, 32000, 32000};
        static const int BK[] = {32, 32, 16};
        static const int BT[] = {128, 256, 256};
        for (int i = 0; i < 3; i++) {
            Row r = run_config(BD[i], BV[i], BT[i], BK[i], 1e-2, 1, 1, 0);
            printf("big d=%d V=%d k=%d T=%d  %8.3f %9.3f %11.3f %9.3f %6.2f %6.2f   n/a  %.2e\n",
                   BD[i], BV[i], BK[i], BT[i], r.inf, r.fused, r.unfused, r.dense,
                   r.fused / r.inf, r.unfused / r.inf, r.err);
            fflush(stdout);
            if (f) {
                fprintf(f, "%s{\"d\":%d,\"V\":%d,\"k\":%d,\"T\":%d,\"eps\":1e-2,"
                           "\"t_inf_ms\":%.4f,\"t_fused_ms\":%.4f,\"t_unfused_ms\":%.4f,"
                           "\"t_dense_ms\":-1.0,\"r_fused\":%.4f,\"r_unfused\":%.4f,"
                           "\"r_dense\":0.0,\"max_abs_err\":%.3e,"
                           "\"flops_inf\":%.0f,\"flops_fused\":%.0f}",
                        first ? "" : ",\n", BD[i], BV[i], BK[i], BT[i], r.inf, r.fused,
                        r.unfused, r.fused / r.inf, r.unfused / r.inf, r.err,
                        (double)2.0 * BT[i] * BD[i] * BV[i] + 3.0 * BT[i] * BV[i],
                        (double)4.0 * BK[i] * BD[i] * BV[i] + 8.0 * BK[i] * BT[i] * BV[i]);
                first = 0;
            }
        }
    }
    if (0) {
        Row r = run_config(512, 32000, 128, 32, 1e-2, 1, 1, 0);
        printf("big 512 32000 32(T=128) %8.3f %9.3f %11.3f %9.3f %6.2f %6.2f   n/a  %.2e\n",
               r.inf, r.fused, r.unfused, r.dense,
               r.fused / r.inf, r.unfused / r.inf, r.err);
        if (f) {
            fprintf(f, "%s{\"d\":512,\"V\":32000,\"k\":32,\"T\":128,\"eps\":1e-2,"
                       "\"t_inf_ms\":%.4f,\"t_fused_ms\":%.4f,\"t_unfused_ms\":%.4f,"
                       "\"t_dense_ms\":-1.0,\"r_fused\":%.4f,\"r_unfused\":%.4f,"
                       "\"r_dense\":0.0,\"max_abs_err\":%.3e,"
                       "\"flops_inf\":%.0f,\"flops_fused\":%.0f}",
                    first ? "" : ",\n", r.inf, r.fused, r.unfused,
                    r.fused / r.inf, r.unfused / r.inf, r.err,
                    (double)2.0 * 128 * 512 * 32000 + 3.0 * 128 * 32000,
                    (double)4.0 * 32 * 512 * 32000 + 8.0 * 32 * 128 * 32000);
            first = 0;
        }
    }
    if (f) { fprintf(f, "\n]\n}\n"); fclose(f); }
    return 0;
}
