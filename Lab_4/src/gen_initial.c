/* gen_initial.c -- writes the initial shock-wave map (over-pressure in kPa) of the DF-61 detonation
 * as an N x N comma separated file (no header).  Usage: gen_initial [N] [output.csv]
 * The same shock_initial() function (common.h) is what the simulation expects.            */
#include "common.h"

int main(int argc, char **argv)
{
    int N = (argc > 1) ? atoi(argv[1]) : DEFAULT_N;
    const char *out = (argc > 2) ? argv[2] : "initial_shockwave.csv";
    if (N < 2) { fprintf(stderr, "usage: %s [N] [out.csv]\n", argv[0]); return 1; }
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            real_t v = shock_initial(dist_to_gz(i, j, N));
            if (j) fputc(',', f);
            if (v == 0.0f) fputc('0', f); else fprintf(f, "%.6g", (double)v);
        }
        fputc('\n', f);
    }
    fclose(f);
    fprintf(stderr, "wrote %s (%d x %d), yield=%.0f kt, ground zero at cell (%.1f, %.1f)\n",
            out, N, N, YIELD_KT, 0.5 * (N - 1), 0.5 * (N - 1));
    return 0;
}
