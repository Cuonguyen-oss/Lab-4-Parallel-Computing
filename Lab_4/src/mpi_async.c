/*
 * mpi_async.c -- Lab 4, version 3: ASYNCHRONOUS distributed simulation (MPI + OpenMP).
 *
 * No global barrier and no blocking communication (lecture Ch.12, "Asynchronous computations":
 * "the waiting can be reduced by not forcing synchronisation at each iteration").
 * Two mechanisms, both keep the result bit-identical to the sequential program:
 *
 *  (a) G = 1 (default): communication/computation OVERLAP with non-blocking MPI_Isend / MPI_Irecv.
 *        post receives + sends of the boundary rows
 *        -> compute the INTERIOR rows (they do not need the halo)        <- hidden communication
 *        -> MPI_Waitall -> compute the 2 BOUNDARY rows
 *      Processes only wait for their two direct neighbours (local synchronisation), never for everybody.
 *
 *  (b) G > 1 (-g G): "s iterations before synchronising" (slide 59). A ghost zone of G rows is exchanged
 *      only once every G time steps; in between each process recomputes the shrinking ghost zone itself
 *      (redundant work) -> G times fewer messages, which pays off on slow networks (Ethernet between
 *      machines).  The wave field also needs its previous time level in the halo, so 4 fields travel.
 *
 * Usage: mpirun -np P [--hostfile hosts.txt --map-by ppr:1:node --bind-to none -x OMP_NUM_THREADS=T] \
 *               ./mpi_async [-n N] [-t iters] [-g G] [-i csv] [-d dump_prefix] [-s stride]
 */
#include "mpi_common.h"

int main(int argc, char **argv)
{
    int provided, rank, np;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &np);

    Opts o;
    if (parse_opts(argc, argv, &o) != 0) {
        if (!rank) fprintf(stderr, "usage: %s [-n N] [-t iters] [-g G] [-i csv] [-d prefix] [-s stride]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const double t_start = MPI_Wtime();
    const Params prm = make_params();
    Local L;
    if (local_setup(&L, &o, comm) != 0) MPI_Abort(comm, 2);
    const int G = L.G, N = L.N, nr = L.nr;
    const int nf = (G > 1) ? 4 : 3;           /* G>1 also needs the previous pressure level in the halo */
    Halo h;
    if (halo_init(&h, &L, nf) != 0) MPI_Abort(comm, 3);
    MPI_Request rq[4];

    MPI_Barrier(comm);
    const double t_setup_end = MPI_Wtime();
    double t_comm = 0.0, t_comp = 0.0;

    const double t0 = MPI_Wtime();
    if (G == 1) {
        /* ======================= (a) overlap of communication and computation ======================= */
        for (int step = 0; step < o.iters; step++) {
            double a = MPI_Wtime();
            real_t *f[3] = { L.T, L.C, L.P };
            halo_pack(&L, f, 3, &h);
            MPI_Irecv(h.recvUp, h.cnt, MPI_FLOAT, h.up, 1, comm, &rq[0]);   /* last row of upper neighbour  */
            MPI_Irecv(h.recvDn, h.cnt, MPI_FLOAT, h.dn, 0, comm, &rq[1]);   /* first row of lower neighbour */
            MPI_Isend(h.sendUp, h.cnt, MPI_FLOAT, h.up, 0, comm, &rq[2]);
            MPI_Isend(h.sendDn, h.cnt, MPI_FLOAT, h.dn, 1, comm, &rq[3]);
            double b = MPI_Wtime();

            /* interior rows 2..nr-1 do not touch the ghost rows -> compute while messages are in flight */
            if (nr > 2)
                step_rows(&prm, N, 2, nr, L.T, L.Tn, L.C, L.Cn, L.P, L.Pp, L.Pn);
            double c = MPI_Wtime();

            MPI_Waitall(4, rq, MPI_STATUSES_IGNORE);                        /* only the exposed part of the comm. */
            halo_unpack(&L, f, 3, &h);
            double d = MPI_Wtime();

            step_rows(&prm, N, 1, 2, L.T, L.Tn, L.C, L.Cn, L.P, L.Pp, L.Pn);              /* first row */
            if (nr > 1)
                step_rows(&prm, N, nr, nr + 1, L.T, L.Tn, L.C, L.Cn, L.P, L.Pp, L.Pn);    /* last row  */
            double e = MPI_Wtime();
            rotate_buffers(&L);

            t_comm += (b - a) + (d - c);
            t_comp += (c - b) + (e - d);
        }
    } else {
        /* ========================= (b) deep halo: synchronise every G steps ========================= */
        int done = 0;
        while (done < o.iters) {
            double a = MPI_Wtime();
            real_t *f[4] = { L.T, L.C, L.P, L.Pp };
            halo_pack(&L, f, 4, &h);
            MPI_Irecv(h.recvUp, h.cnt, MPI_FLOAT, h.up, 1, comm, &rq[0]);
            MPI_Irecv(h.recvDn, h.cnt, MPI_FLOAT, h.dn, 0, comm, &rq[1]);
            MPI_Isend(h.sendUp, h.cnt, MPI_FLOAT, h.up, 0, comm, &rq[2]);
            MPI_Isend(h.sendDn, h.cnt, MPI_FLOAT, h.dn, 1, comm, &rq[3]);
            MPI_Waitall(4, rq, MPI_STATUSES_IGNORE);
            halo_unpack(&L, f, 4, &h);
            double b = MPI_Wtime();
            t_comm += (b - a);

            int gs = (o.iters - done < G) ? (o.iters - done) : G;
            for (int k = 1; k <= gs; k++) {
                double c = MPI_Wtime();
                /* step k is valid on rows [k, rows-k): the valid region shrinks by one row per step */
                step_rows(&prm, N, k, L.rows - k, L.T, L.Tn, L.C, L.Cn, L.P, L.Pp, L.Pn);
                zero_outside(&L, L.Tn); zero_outside(&L, L.Cn); zero_outside(&L, L.Pn);
                rotate_buffers(&L);
                t_comp += MPI_Wtime() - c;
            }
            done += gs;
        }
    }
    MPI_Barrier(comm);
    const double t_loop = MPI_Wtime() - t0;

    finish(&L, &o, "async", t_start, t_setup_end, t_loop, t_comm, t_comp, comm);
    halo_free(&h);
    local_free(&L);
    MPI_Finalize();
    return 0;
}
