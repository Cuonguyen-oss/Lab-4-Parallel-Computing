/*
 * common.h  --  Parallel Computing (CO3068) - Lab 4: DF-61 ICBM detonation simulation
 *
 * Shared by the sequential program and by both distributed (MPI + OpenMP) programs:
 *   - model constants and the three 3x3 convolution kernels,
 *   - analytic initial conditions (heat, radioactive contamination),
 *   - the single-step stencil routine step_rows()  (the ONLY place where physics lives),
 *   - CSV reader, checksum/statistics, down-sampled dump, result printing.
 *
 * Because every implementation calls the very same step_rows() with identical
 * floating-point expressions (and is compiled with -ffp-contract=off), the three
 * programs produce BIT-IDENTICAL fields, so a simple hash comparison verifies them.
 *
 * Storage layout: every field is a padded row-major array of (rows) x (N+2) floats.
 * Columns 0 and N+1 are permanent zero columns (zero boundary condition), so the
 * inner loop needs no branches.  Rows are handled by the caller (ghost rows).
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

typedef float real_t;

/* ------------------------------------------------------------------ scenario */
#define YIELD_KT      5000.0     /* DF-61 warhead yield used in this lab: 5000 kt      */
#define CELL_M        25.0       /* one grid cell = 25 m  -> 4000 cells = 100 km       */
#define DEFAULT_N     4000       /* map size 4000 x 4000                               */
#define DEFAULT_ITERS 100        /* 100 iterations, 1 iteration = 1 s = 1 convolution  */
#define FLUSH_EPS     1e-12f     /* |v| < eps is flushed to 0 (avoids denormal slow-down) */
#define P_PEAK_KPA    500.0      /* peak over-pressure of the initial shock ring [kPa] */

/* ------------------------------------------------------------ kernel parameters */
typedef struct {
    /* heat diffusion  : T' = cool * ( hc*T + hn*T[i-1,j] + hs*T[i+1,j] + hw*T[i,j-1] + he*T[i,j+1] ) */
    real_t hc, hn, hs, hw, he, cool;
    /* radioactive fallout (diffusion + wind + decay) : same 5-point form                          */
    real_t rc, rn, rs, rw, re, decay;
    /* shock wave: P' = damp * ( 2P - Pprev + c2 * Laplacian(P) )                                   */
    real_t c2, damp;
} Params;

static inline Params make_params(void)
{
    Params p;
    const double alpha = 0.20;                 /* thermal diffusivity (<= 0.25 for stability)    */
    p.hc = (real_t)(1.0 - 4.0 * alpha);
    p.hn = p.hs = p.hw = p.he = (real_t)alpha;
    p.cool = (real_t)0.999;                    /* radiative cooling per second                   */

    const double D = 0.10, u = 0.20, v = 0.10; /* diffusion, wind to the east (+j), wind to the south (+i) */
    p.rc = (real_t)(1.0 - 4.0 * D - u - v);    /* up-wind (first order) advection + diffusion   */
    p.rn = (real_t)(D + v);                    /* cell i-1 (north) feeds us when wind blows south */
    p.rs = (real_t)D;
    p.rw = (real_t)(D + u);                    /* cell j-1 (west) feeds us when wind blows east   */
    p.re = (real_t)D;
    p.decay = (real_t)0.9995;                  /* radioactive decay per second                    */

    const double c = 0.5;                      /* wave speed in cells/s  (CFL: c <= 1/sqrt(2))    */
    p.c2 = (real_t)(c * c);
    p.damp = (real_t)0.998;                    /* energy loss of the shock front per second       */
    return p;
}

/* ------------------------------------------------------ analytic initial fields */
static inline double fireball_radius_cells(void)      /* Rf ~ 66 * W^0.4 metres */
{
    return 66.0 * pow(YIELD_KT, 0.4) / CELL_M;
}
static inline real_t flush_small(real_t v)
{
    return (v < FLUSH_EPS && v > -FLUSH_EPS) ? (real_t)0.0f : v;
}
/* r = distance from ground zero in cells */
static inline real_t heat_initial(double r)      /* normalised temperature, 1.0 at ground zero  */
{
    double x = r / fireball_radius_cells();
    return flush_small((real_t)exp(-x * x));
}
static inline real_t rad_initial(double r)       /* normalised contamination concentration      */
{
    double x = r / (0.75 * fireball_radius_cells());
    return flush_small((real_t)exp(-x * x));
}
static inline real_t shock_initial(double r)     /* over-pressure ring [kPa] at the fireball edge */
{
    double rf = fireball_radius_cells();
    double x = (r - rf) / (0.25 * rf);
    return flush_small((real_t)(P_PEAK_KPA * exp(-x * x)));
}
static inline double dist_to_gz(int gi, int gj, int N)   /* gi,gj: 0-based global cell indices */
{
    double c = 0.5 * (N - 1);
    double dy = gi - c, dx = gj - c;
    return sqrt(dx * dx + dy * dy);
}

/* ---------------------------------------------------------- the stencil kernel */
/* Computes rows [r0, r1) of the NEXT state of all three fields from the CURRENT state.
 * Row i reads rows i-1 and i+1, so those must exist/be valid (ghost rows).
 * Parallelised with OpenMP when compiled with -fopenmp (static schedule over rows).    */
static inline void step_rows(const Params *prm, int N, int r0, int r1,
                             const real_t *restrict T, real_t *restrict Tn,
                             const real_t *restrict C, real_t *restrict Cn,
                             const real_t *restrict P, const real_t *restrict Pp,
                             real_t *restrict Pn)
{
    const size_t W = (size_t)N + 2;
    const real_t hc = prm->hc, hn = prm->hn, hs = prm->hs, hw = prm->hw, he = prm->he, cool = prm->cool;
    const real_t rc = prm->rc, rn = prm->rn, rs = prm->rs, rw = prm->rw, re = prm->re, decay = prm->decay;
    const real_t c2 = prm->c2, damp = prm->damp;

#pragma omp parallel for schedule(static)
    for (int i = r0; i < r1; i++) {
        const size_t o = (size_t)i * W;
        for (int j = 1; j <= N; j++) {
            const size_t k = o + (size_t)j;
            /* 1) heat diffusion : 3x3 kernel [0 hn 0; hw hc he; 0 hs 0] */
            real_t t = hc * T[k] + hn * T[k - W] + hs * T[k + W] + hw * T[k - 1] + he * T[k + 1];
            Tn[k] = flush_small(t * cool);
            /* 2) radioactive contamination : kernel with wind bias */
            real_t c = rc * C[k] + rn * C[k - W] + rs * C[k + W] + rw * C[k - 1] + re * C[k + 1];
            Cn[k] = flush_small(c * decay);
            /* 3) shock wave : damped 2-D wave equation (leap-frog), Laplacian = 3x3 convolution */
            real_t lap = P[k - W] + P[k + W] + P[k - 1] + P[k + 1] - 4.0f * P[k];
            real_t p = 2.0f * P[k] - Pp[k] + c2 * lap;
            Pn[k] = flush_small(p * damp);
        }
    }
}

/* ----------------------------------------------------------------- utilities */
static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline int is_sep(char c) { return c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

/* Reads an N x N comma separated file (no header) into out[N*N] (row-major, unpadded). */
static inline int read_csv_grid(const char *path, int N, real_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return -1; }
    fclose(f);
    buf[sz] = '\0';
    char *p = buf, *end;
    size_t total = (size_t)N * (size_t)N;
    for (size_t k = 0; k < total; k++) {
        while (is_sep(*p)) p++;
        out[k] = strtof(p, &end);
        if (end == p) {
            fprintf(stderr, "%s: parse error / too few values at element %zu (expected %d x %d)\n", path, k, N, N);
            free(buf);
            return -1;
        }
        p = end;
    }
    while (is_sep(*p)) p++;
    if (*p != '\0') { fprintf(stderr, "%s: more than %d x %d values\n", path, N, N); free(buf); return -1; }
    free(buf);
    return 0;
}

/* Statistics of rows [r0,r1) of a padded array; grow0 = global index of local row r0.
 * hash is position dependent but order independent (sum), so it can be MPI_SUM-reduced. */
static inline void field_stats(const real_t *A, int N, int r0, int r1, int grow0,
                               uint64_t *hash, double *sum, double *mx)
{
    const size_t W = (size_t)N + 2;
    uint64_t h = 0; double s = 0.0, m = -1e300;
    for (int i = r0; i < r1; i++) {
        for (int j = 1; j <= N; j++) {
            real_t v = A[(size_t)i * W + j];
            uint32_t b; memcpy(&b, &v, 4);
            uint64_t gi = (uint64_t)(grow0 + (i - r0)) * (uint64_t)N + (uint64_t)(j - 1);
            h += (uint64_t)b * ((gi * 0x9E3779B97F4A7C15ULL) | 1ULL);
            s += (double)v;
            if ((double)v > m) m = (double)v;
        }
    }
    *hash = h; *sum = s; *mx = m;
}

/* ---- down-sampled dump (every `stride`-th row / column) used for plots in the report ---- */
static inline int dump_ncols(int N, int stride) { return (N + stride - 1) / stride; }
static inline int count_multiples(int a, int b, int s)       /* #multiples of s in [a,b) */
{
    return (b + s - 1) / s - (a + s - 1) / s;
}
/* Extract from padded arrays rows [r0,r0+nr) (global index of r0 = grow0) the selected rows.
 * out layout: for each selected row: ncols heat, ncols rad, ncols shock.  Returns #rows. */
static inline int extract_strided(const real_t *T, const real_t *C, const real_t *P, int N,
                                  int r0, int nr, int grow0, int stride, real_t *out)
{
    const size_t W = (size_t)N + 2;
    const int nc = dump_ncols(N, stride);
    int cnt = 0;
    for (int i = 0; i < nr; i++) {
        int g = grow0 + i;
        if (g % stride) continue;
        const size_t o = (size_t)(r0 + i) * W + 1;
        for (int c = 0; c < nc; c++) {
            out[(size_t)cnt * 3 * nc + 0 * nc + c] = T[o + (size_t)c * stride];
            out[(size_t)cnt * 3 * nc + 1 * nc + c] = C[o + (size_t)c * stride];
            out[(size_t)cnt * 3 * nc + 2 * nc + c] = P[o + (size_t)c * stride];
        }
        cnt++;
    }
    return cnt;
}
static inline void write_dump_files(const char *prefix, const real_t *buf, int nrows, int N, int stride)
{
    static const char *names[3] = {"heat", "rad", "shock"};
    const int nc = dump_ncols(N, stride);
    for (int f = 0; f < 3; f++) {
        char path[512];
        snprintf(path, sizeof path, "%s_%s.csv", prefix, names[f]);
        FILE *fp = fopen(path, "w");
        if (!fp) { fprintf(stderr, "cannot write %s\n", path); continue; }
        for (int r = 0; r < nrows; r++) {
            for (int c = 0; c < nc; c++)
                fprintf(fp, c ? ",%.6g" : "%.6g", (double)buf[(size_t)r * 3 * nc + (size_t)f * nc + c]);
            fputc('\n', fp);
        }
        fclose(fp);
    }
}

/* --------------------------------------------------------------- reporting */
typedef struct {
    const char *mode; int N, iters, procs, threads, ghost;
    double t_setup, t_loop, t_total, t_comm, t_comp;
    uint64_t hash[3]; double sum[3], mx[3];
} Result;

static inline void print_result(const Result *r)
{
    static const char *nm[3] = {"heat ", "rad  ", "shock"};
    printf("==================== RESULT ====================\n");
    printf("mode=%s N=%d iters=%d procs=%d threads=%d ghost=%d\n",
           r->mode, r->N, r->iters, r->procs, r->threads, r->ghost);
    printf("time_setup_s=%.6f  time_loop_s=%.6f  time_total_s=%.6f\n", r->t_setup, r->t_loop, r->t_total);
    printf("time_comp_s =%.6f  time_comm_s=%.6f   (max over ranks)\n", r->t_comp, r->t_comm);
    for (int f = 0; f < 3; f++)
        printf("%s: hash=0x%016llx  sum=%.9e  max=%.9e\n", nm[f],
               (unsigned long long)r->hash[f], r->sum[f], r->mx[f]);
    printf("CSV,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%016llx,%016llx,%016llx\n",
           r->mode, r->N, r->iters, r->procs, r->threads, r->ghost,
           r->t_setup, r->t_loop, r->t_total, r->t_comp, r->t_comm,
           (unsigned long long)r->hash[0], (unsigned long long)r->hash[1], (unsigned long long)r->hash[2]);
    printf("================================================\n");
}

#endif /* COMMON_H */
