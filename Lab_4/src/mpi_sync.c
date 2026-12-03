/*
 * mpi_sync.c -- Lab 4, version 2: SYNCHRONOUS distributed simulation (MPI + OpenMP).
 *
 * "Fully synchronous" / BSP style (lecture Ch.12): every time step is one superstep
 *      1. communication : blocking halo exchange with MPI_Sendrecv (deadlock-free, no buffering needed)
 *      2. computation   : OpenMP-parallel stencil over all rows of the block
 *      3. synchronisation: MPI_Barrier - nobody starts step t+1 before everybody finished step t.
 *
 * Usage: mpirun -np P [--hostfile hosts.txt --map-by ppr:1:node --bind-to none -x OMP_NUM_THREADS=T] \
 *               ./mpi_sync [-n N] [-t iters] [-i csv] [-d dump_prefix] [-s stride]
 */
#include "mpi_common.h"

int main(int argc, char **argv)
{
    int provided, rank, np;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);   /* MPI calls only from the master thread */
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);

    Opts o;
    if (parse_opts(argc, argv, &o) != 0) {
        if (!rank) fprintf(stderr, "usage: %s [-n N] [-t iters] [-i csv] [-d prefix] [-s stride]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    o.G = 1;                                   /* synchronous version: one ghost row per side */

    const double t_start = MPI_Wtime();
    const Params prm = make_params();
    Local L;
    if (local_setup(&L, &o, comm) != 0) MPI_Abort(comm, 2);
    Halo h;
    if (halo_init(&h, &L, 3) != 0) MPI_Abort(comm, 3);   /* 3 fields travel: heat, radiation, pressure */
    const int N = L.N, nr = L.nr;

    MPI_Barrier(comm);
    const double t_setup_end = MPI_Wtime();
    double t_comm = 0.0, t_comp = 0.0;

    const double t0 = MPI_Wtime();
    for (int step = 0; step < o.iters; step++) {
        /* ---- 1. communication: blocking, paired send/recv ---- */
        double a = MPI_Wtime();
        real_t *f[3] = { L.T, L.C, L.P };
        halo_pack(&L, f, 3, &h);
        /* my first row goes up while the first row of my lower neighbour arrives (-> my bottom ghost) */
        MPI_Sendrecv(h.sendUp, h.cnt, MPI_FLOAT, h.up, 0,
                     h.recvDn, h.cnt, MPI_FLOAT, h.dn, 0, comm, MPI_STATUS_IGNORE);
        /* my last row goes down while the last row of my upper neighbour arrives (-> my top ghost) */
        MPI_Sendrecv(h.sendDn, h.cnt, MPI_FLOAT, h.dn, 1,
                     h.recvUp, h.cnt, MPI_FLOAT, h.up, 1, comm, MPI_STATUS_IGNORE);
        halo_unpack(&L, f, 3, &h);
        double b = MPI_Wtime();

        /* ---- 2. computation: all owned rows 1..nr, shared among the OpenMP threads ---- */
        step_rows(&prm, N, 1, nr + 1, L.T, L.Tn, L.C, L.Cn, L.P, L.Pp, L.Pn);
        double c = MPI_Wtime();
        rotate_buffers(&L);

        /* ---- 3. global synchronisation (end of the superstep) ---- */
        MPI_Barrier(comm);
        double d = MPI_Wtime();
        t_comm += (b - a) + (d - c);
        t_comp += (c - b);
    }
    MPI_Barrier(comm);
    const double t_loop = MPI_Wtime() - t0;

    finish(&L, &o, "sync", t_start, t_setup_end, t_loop, t_comm, t_comp, comm);
    halo_free(&h);
    local_free(&L);
    MPI_Finalize();
    return 0;
}
