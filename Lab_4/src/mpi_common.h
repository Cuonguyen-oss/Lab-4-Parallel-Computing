/*
 * mpi_common.h -- helpers shared by mpi_sync.c and mpi_async.c  (Lab 4, distributed MPI + OpenMP)
 *
 * Parallel design (hybrid model, see the report):
 *   - 1-D "strip" domain decomposition: the N rows of the map are split in contiguous blocks over the
 *     MPI processes (one or more processes per machine).  Strips need only 2 neighbours and 2 messages
 *     per step (lecture Ch.12, "Strip partition").
 *   - each process keeps G ghost rows above and below its block; they are refreshed by halo exchange.
 *   - inside a process the rows of the block are shared among OpenMP threads (see step_rows()).
 *   - rank 0 reads the CSV and MPI_Scatterv's the rows; results are collected with MPI_Reduce /
 *     MPI_Gatherv.
 */
#ifndef MPI_COMMON_H
#define MPI_COMMON_H

#include <mpi.h>
#include "common.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int N, np, rank;
    int G;            /* ghost depth (rows)                                         */
    int nr, start;    /* number of owned rows, global index of the first owned row  */
    int rows;         /* nr + 2G local rows                                         */
    size_t W;         /* row stride = N + 2                                         */
    real_t *T, *Tn, *C, *Cn, *P, *Pp, *Pn;
} Local;

typedef struct { int N, iters, G, stride; const char *csv, *dump; } Opts;

static inline int num_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* Simple argument parser (thread-safe, no getopt state). Returns 0 on success. */
static inline int parse_opts(int argc, char **argv, Opts *o)
{
    o->N = DEFAULT_N; o->iters = DEFAULT_ITERS; o->G = 1; o->stride = 0;
    o->csv = "data/initial_shockwave.csv"; o->dump = NULL;
    for (int a = 1; a < argc; a++) {
        if (argv[a][0] != '-' || argv[a][1] == '\0' || a + 1 >= argc) return -1;
        char f = argv[a][1];
        const char *v = argv[++a];
        switch (f) {
        case 'n': o->N = atoi(v); break;
        case 't': o->iters = atoi(v); break;
        case 'g': o->G = atoi(v); break;
        case 'i': o->csv = v; break;
        case 'd': o->dump = v; break;
        case 's': o->stride = atoi(v); break;
        default: return -1;
        }
    }
    if (o->N < 2 || o->iters < 0 || o->G < 1) return -1;
    if (o->stride <= 0) o->stride = (o->N >= 50) ? o->N / 50 : 1;
    return 0;
}

/* Balanced block decomposition: the first (N mod np) ranks get one extra row. */
static inline void decompose(int N, int np, int rank, int *start, int *nr)
{
    int base = N / np, rem = N % np;
    *nr = base + (rank < rem ? 1 : 0);
    *start = rank * base + (rank < rem ? rank : rem);
}

/* ---------------------------------------------------------------- local storage */
static inline int local_alloc(Local *L)
{
    L->W = (size_t)L->N + 2;
    L->rows = L->nr + 2 * L->G;
    size_t sz = (size_t)L->rows * L->W;
    real_t **arr[7] = { &L->T, &L->Tn, &L->C, &L->Cn, &L->P, &L->Pp, &L->Pn };
    for (int a = 0; a < 7; a++) {
        *arr[a] = (real_t *)malloc(sz * sizeof(real_t));
        if (!*arr[a]) return -1;
    }
    /* first-touch initialisation with the same static row distribution that step_rows() uses,
       so that each thread's rows live in its own NUMA node. */
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L->rows; i++)
        for (int a = 0; a < 7; a++)
            memset(*arr[a] + (size_t)i * L->W, 0, L->W * sizeof(real_t));
    return 0;
}

static inline void local_free(Local *L)
{
    free(L->T); free(L->Tn); free(L->C); free(L->Cn); free(L->P); free(L->Pp); free(L->Pn);
}

/* Rank 0 reads the CSV and scatters it; every rank then builds its initial fields.
 * Returns 0 on success (same value on all ranks). */
static inline int local_setup(Local *L, const Opts *o, MPI_Comm comm)
{
    int rank, np;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);
    L->N = o->N; L->np = np; L->rank = rank; L->G = o->G;
    if (np > o->N) { if (!rank) fprintf(stderr, "more processes (%d) than rows (%d)\n", np, o->N); return -1; }
    decompose(o->N, np, rank, &L->start, &L->nr);
    if (L->nr < L->G) {
        if (!rank) fprintf(stderr, "ghost depth G=%d larger than the %d rows of a block; use fewer processes or smaller G\n", L->G, L->nr);
        return -1;
    }
    if (local_alloc(L) != 0) { fprintf(stderr, "rank %d: out of memory\n", rank); return -1; }

    const int N = L->N;
    int *counts = (int *)malloc(sizeof(int) * (size_t)np), *displs = (int *)malloc(sizeof(int) * (size_t)np);
    for (int r = 0; r < np; r++) {
        int s, n; decompose(N, np, r, &s, &n);
        counts[r] = n * N; displs[r] = s * N;
    }
    real_t *full = NULL, *mine = (real_t *)malloc((size_t)L->nr * (size_t)N * sizeof(real_t));
    int err = 0;
    if (rank == 0) {
        full = (real_t *)malloc((size_t)N * (size_t)N * sizeof(real_t));
        if (!full || read_csv_grid(o->csv, N, full) != 0) err = 1;
    }
    MPI_Bcast(&err, 1, MPI_INT, 0, comm);
    if (!err)
        MPI_Scatterv(full, counts, displs, MPI_FLOAT, mine, L->nr * N, MPI_FLOAT, 0, comm);
    free(full); free(counts); free(displs);
    if (err) { free(mine); return -1; }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < L->nr; i++) {
        const size_t o_ = (size_t)(L->G + i) * L->W + 1;
        for (int j = 0; j < N; j++) {
            double r = dist_to_gz(L->start + i, j, N);
            L->T[o_ + j] = heat_initial(r);
            L->C[o_ + j] = rad_initial(r);
            L->P[o_ + j] = L->Pp[o_ + j] = mine[(size_t)i * N + j];   /* zero initial velocity */
        }
    }
    free(mine);
    return 0;
}

/* ------------------------------------------------------------------ halo exchange */
typedef struct { real_t *sendUp, *sendDn, *recvUp, *recvDn; int cnt; int up, dn; } Halo;

static inline int halo_init(Halo *h, const Local *L, int nf)
{
    h->cnt = nf * L->G * L->N;
    h->sendUp = (real_t *)malloc(sizeof(real_t) * (size_t)h->cnt);
    h->sendDn = (real_t *)malloc(sizeof(real_t) * (size_t)h->cnt);
    h->recvUp = (real_t *)calloc((size_t)h->cnt, sizeof(real_t));
    h->recvDn = (real_t *)calloc((size_t)h->cnt, sizeof(real_t));
    h->up = (L->rank > 0) ? L->rank - 1 : MPI_PROC_NULL;
    h->dn = (L->rank < L->np - 1) ? L->rank + 1 : MPI_PROC_NULL;
    return (h->sendUp && h->sendDn && h->recvUp && h->recvDn) ? 0 : -1;
}
static inline void halo_free(Halo *h) { free(h->sendUp); free(h->sendDn); free(h->recvUp); free(h->recvDn); }

/* Pack the first G owned rows (-> upper neighbour) and the last G owned rows (-> lower neighbour)
 * of the nf fields f[0..nf-1] into contiguous message buffers. */
static inline void halo_pack(const Local *L, real_t *const f[], int nf, Halo *h)
{
    const size_t N = (size_t)L->N;
    for (int fi = 0; fi < nf; fi++)
        for (int g = 0; g < L->G; g++) {
            size_t off = ((size_t)fi * L->G + g) * N;
            memcpy(h->sendUp + off, f[fi] + (size_t)(L->G + g) * L->W + 1, N * sizeof(real_t));
            memcpy(h->sendDn + off, f[fi] + (size_t)(L->nr + g) * L->W + 1, N * sizeof(real_t));
        }
}
/* Copy received rows into the ghost rows (skipped for missing neighbours: ghost rows stay 0). */
static inline void halo_unpack(const Local *L, real_t *const f[], int nf, const Halo *h)
{
    const size_t N = (size_t)L->N;
    for (int fi = 0; fi < nf; fi++)
        for (int g = 0; g < L->G; g++) {
            size_t off = ((size_t)fi * L->G + g) * N;
            if (h->up != MPI_PROC_NULL)
                memcpy(f[fi] + (size_t)g * L->W + 1, h->recvUp + off, N * sizeof(real_t));
            if (h->dn != MPI_PROC_NULL)
                memcpy(f[fi] + (size_t)(L->G + L->nr + g) * L->W + 1, h->recvDn + off, N * sizeof(real_t));
        }
}
/* Ghost rows that lie OUTSIDE the map (above row 0 / below row N-1) must stay zero. */
static inline void zero_outside(const Local *L, real_t *A)
{
    if (L->rank == 0)
        memset(A, 0, (size_t)L->G * L->W * sizeof(real_t));
    if (L->rank == L->np - 1)
        memset(A + (size_t)(L->G + L->nr) * L->W, 0, (size_t)L->G * L->W * sizeof(real_t));
}
static inline void rotate_buffers(Local *L)
{
    real_t *s;
    s = L->T;  L->T = L->Tn;  L->Tn = s;
    s = L->C;  L->C = L->Cn;  L->Cn = s;
    s = L->Pp; L->Pp = L->P;  L->P = L->Pn; L->Pn = s;
}

/* ------------------------------------------------------------- final collection */
static inline void finish(const Local *L, const Opts *o, const char *mode,
                          double t_start, double t_setup_end, double t_loop, double t_comm, double t_comp,
                          MPI_Comm comm)
{
    const int N = L->N;
    unsigned long long hl[3], hg[3] = {0, 0, 0};
    double sl[3], sg[3] = {0, 0, 0}, ml[3], mg[3] = {0, 0, 0};
    const real_t *fld[3] = { L->T, L->C, L->P };
    for (int f = 0; f < 3; f++) {
        uint64_t h; double s, m;
        field_stats(fld[f], N, L->G, L->G + L->nr, L->start, &h, &s, &m);
        hl[f] = h; sl[f] = s; ml[f] = m;
    }
    MPI_Reduce(hl, hg, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm);
    MPI_Reduce(sl, sg, 3, MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(ml, mg, 3, MPI_DOUBLE, MPI_MAX, 0, comm);

    if (o->dump) {
        const int nc = dump_ncols(N, o->stride);
        int *counts = (int *)malloc(sizeof(int) * (size_t)L->np), *displs = (int *)malloc(sizeof(int) * (size_t)L->np);
        int total = 0;
        for (int r = 0; r < L->np; r++) {
            int s, n; decompose(N, L->np, r, &s, &n);
            int c = count_multiples(s, s + n, o->stride);
            counts[r] = c * 3 * nc; displs[r] = total * 3 * nc; total += c;
        }
        real_t *mine = (real_t *)malloc(sizeof(real_t) * ((size_t)counts[L->rank] + 1));
        extract_strided(L->T, L->C, L->P, N, L->G, L->nr, L->start, o->stride, mine);
        real_t *all = (L->rank == 0) ? (real_t *)malloc(sizeof(real_t) * ((size_t)total * 3 * nc + 1)) : NULL;
        MPI_Gatherv(mine, counts[L->rank], MPI_FLOAT, all, counts, displs, MPI_FLOAT, 0, comm);
        if (L->rank == 0) write_dump_files(o->dump, all, total, N, o->stride);
        free(mine); free(all); free(counts); free(displs);
    }

    double tl[3] = { t_loop, t_comm, t_comp }, tg[3] = { 0, 0, 0 };
    double tt = MPI_Wtime() - t_start, ttg = 0;
    MPI_Reduce(tl, tg, 3, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&tt, &ttg, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (L->rank == 0) {
        Result r;
        r.mode = mode; r.N = N; r.iters = o->iters; r.procs = L->np; r.threads = num_threads(); r.ghost = L->G;
        r.t_setup = t_setup_end - t_start; r.t_loop = tg[0]; r.t_total = ttg; r.t_comm = tg[1]; r.t_comp = tg[2];
        for (int f = 0; f < 3; f++) { r.hash[f] = hg[f]; r.sum[f] = sg[f]; r.mx[f] = mg[f]; }
        print_result(&r);
    }
}

#endif /* MPI_COMMON_H */
