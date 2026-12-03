/* sim_seq.c -- Lab 4, version 1: SEQUENTIAL simulation (reference + baseline for speed-up).
 * Usage: sim_seq [-n N] [-t iters] [-i initial_shockwave.csv] [-d dump_prefix] [-s stride] */
#include "common.h"
#include <unistd.h>

int main(int argc, char **argv)
{
    int N = DEFAULT_N, iters = DEFAULT_ITERS, stride = 0, opt;
    const char *csv = "data/initial_shockwave.csv", *dump = NULL;
    while ((opt = getopt(argc, argv, "n:t:i:d:s:")) != -1) {
        switch (opt) {
        case 'n': N = atoi(optarg); break;
        case 't': iters = atoi(optarg); break;
        case 'i': csv = optarg; break;
        case 'd': dump = optarg; break;
        case 's': stride = atoi(optarg); break;
        default: fprintf(stderr, "usage: %s [-n N] [-t iters] [-i csv] [-d prefix] [-s stride]\n", argv[0]); return 1;
        }
    }
    if (N < 2 || iters < 0) { fprintf(stderr, "bad N / iters\n"); return 1; }
    if (stride <= 0) stride = (N >= 50) ? N / 50 : 1;

    double t_start = now_sec();
    const Params prm = make_params();
    const size_t W = (size_t)N + 2, rows = (size_t)N + 2, sz = rows * W;

    real_t *T = calloc(sz, sizeof(real_t)), *Tn = calloc(sz, sizeof(real_t));
    real_t *C = calloc(sz, sizeof(real_t)), *Cn = calloc(sz, sizeof(real_t));
    real_t *P = calloc(sz, sizeof(real_t)), *Pp = calloc(sz, sizeof(real_t)), *Pn = calloc(sz, sizeof(real_t));
    real_t *tmp = malloc((size_t)N * N * sizeof(real_t));
    if (!T || !Tn || !C || !Cn || !P || !Pp || !Pn || !tmp) { fprintf(stderr, "out of memory\n"); return 1; }

    /* --- initial conditions: shock wave from CSV, heat & radiation from the analytic formulas --- */
    if (read_csv_grid(csv, N, tmp) != 0) return 1;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            size_t k = (size_t)(i + 1) * W + (size_t)(j + 1);
            double r = dist_to_gz(i, j, N);
            T[k] = heat_initial(r);
            C[k] = rad_initial(r);
            P[k] = Pp[k] = tmp[(size_t)i * N + j];       /* zero initial velocity */
        }
    free(tmp);
    double t_setup = now_sec() - t_start;

    /* ----------------------------------------------------------------- time loop */
    double t0 = now_sec();
    for (int step = 0; step < iters; step++) {
        step_rows(&prm, N, 1, N + 1, T, Tn, C, Cn, P, Pp, Pn);
        real_t *s;
        s = T;  T = Tn;  Tn = s;
        s = C;  C = Cn;  Cn = s;
        s = Pp; Pp = P;  P = Pn; Pn = s;                 /* rotate the three wave buffers */
    }
    double t_loop = now_sec() - t0;

    Result r = { "seq", N, iters, 1, 1, 0, t_setup, t_loop, 0, 0, t_loop, {0}, {0}, {0} };  /* t_comm = 0, t_comp = t_loop */
    field_stats(T, N, 1, N + 1, 0, &r.hash[0], &r.sum[0], &r.mx[0]);
    field_stats(C, N, 1, N + 1, 0, &r.hash[1], &r.sum[1], &r.mx[1]);
    field_stats(P, N, 1, N + 1, 0, &r.hash[2], &r.sum[2], &r.mx[2]);
    if (dump) {
        int nc = dump_ncols(N, stride), nsel = count_multiples(0, N, stride);
        real_t *buf = malloc((size_t)nsel * 3 * nc * sizeof(real_t));
        int got = extract_strided(T, C, P, N, 1, N, 0, stride, buf);
        write_dump_files(dump, buf, got, N, stride);
        free(buf);
    }
    r.t_total = now_sec() - t_start;
    print_result(&r);
    free(T); free(Tn); free(C); free(Cn); free(P); free(Pp); free(Pn);
    return 0;
}
