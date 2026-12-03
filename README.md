# CO3068 Parallel Computing - Lab 4: Distributed simulation of a DF-61 ICBM detonation

Student: Nguyễn Phú Cường - 2452175

Heat diffusion, radioactive contamination and shock-wave blast on a 4000 x 4000 map (25 m cells, 5000 kt),
100 iterations of 1 s (one 3x3 convolution each). Three versions that share ONE stencil routine
(`src/common.h: step_rows`) and therefore give **bit-identical results**:

| Version | Program | Technique |
|---|---|---|
| 1 sequential | `bin/sim_seq` | reference / baseline |
| 2 synchronous | `bin/mpi_sync` | MPI + OpenMP, strips, blocking `MPI_Sendrecv` halo exchange + `MPI_Barrier` every step (BSP) |
| 3 asynchronous | `bin/mpi_async` | MPI + OpenMP, non-blocking `MPI_Isend/Irecv` overlapped with the interior computation, no barrier; option `-g G` = deep halo (synchronise every G steps) |

## Contents
```
src/common.h          constants, kernels, initial fields, step_rows(), CSV reader, hash, reporting
src/sim_seq.c         version 1
src/mpi_common.h      decomposition, halo pack/unpack, Scatterv/Gatherv/Reduce helpers
src/mpi_sync.c        version 2
src/mpi_async.c       version 3
src/gen_initial.c     generator of the initial shock-wave CSV
data/initial_shockwave.csv   initial shock wave (over-pressure in kPa), 4000 lines x 4000 values, no header
build.sh              compile everything          run_verify.sh    check that all versions agree
run_benchmark.sh      runtime comparison          hosts.txt        example Open MPI hostfile
scripts/analyze.py    tables + speed-up figures   scripts/plot_fields.py  maps of the three fields
report/Lab_4_Report.docx / .pdf   report (theory, design, analysis; results section to be filled)
```

## Requirements
Linux, GCC, Open MPI (`sudo apt install build-essential openmpi-bin libopenmpi-dev`), Python 3 with matplotlib
(only for the scripts in `scripts/`).

## Build
```bash
./build.sh                         # -O3 -ffp-contract=off, creates ./bin (and the CSV if it is missing)
OPT="-O3 -march=native" ./build.sh # only if every node has the same CPU
```
Regenerate the CSV (any size N): `./bin/gen_initial 4000 data/initial_shockwave.csv`

## Run on one machine
```bash
./bin/sim_seq   -n 4000 -t 100 -i data/initial_shockwave.csv
OMP_NUM_THREADS=4 mpirun -np 2 --bind-to none -x OMP_NUM_THREADS ./bin/mpi_sync  -i data/initial_shockwave.csv
OMP_NUM_THREADS=4 mpirun -np 2 --bind-to none -x OMP_NUM_THREADS ./bin/mpi_async -i data/initial_shockwave.csv
```
Options (all programs): `-n N` map size (default 4000), `-t iters` (100), `-i file.csv`,
`-d prefix -s stride` write down-sampled final maps `prefix_heat.csv`, `prefix_rad.csv`, `prefix_shock.csv`,
`-g G` ghost depth (async only, default 1, needs G <= rows per process).

## Run on several machines (distributed Open MPI)
1. Install Open MPI on **every** node; put the project (binaries, `data/`) at the **same path** on every node
   (shared folder or `rsync -a Lab_4_2452175/ user@node:~/Lab_4_2452175/`).
2. Password-less SSH between all nodes: `ssh-keygen` then `ssh-copy-id <USER>@<IP>` for every other node.
3. Edit `hosts.txt` (`<ip> slots=<cores>`), copy it to every node.
4. One process per machine, OpenMP threads inside:
```bash
mpirun -np 3 --hostfile hosts.txt --map-by ppr:1:node --bind-to none \
       -x OMP_NUM_THREADS=4 ./bin/mpi_async -n 4000 -t 100 -i data/initial_shockwave.csv
```
`--bind-to none` prevents Open MPI from pinning all threads of a process on one core.
If you ask for more processes than nodes with `ppr:1:node` Open MPI reports an error (see the lab handout).

## Verify and measure
```bash
./run_verify.sh                    # sequential vs sync vs async: all three hashes must be equal
HOSTFILE=hosts.txt PPN=1 NP_LIST="1 2 3" THREADS_LIST="1 2 4" REPS=5 ./run_benchmark.sh
python3 scripts/analyze.py         # results/results_tables.md, fig_speedup.png, fig_breakdown.png, fig_ghost.png
./bin/sim_seq -t 0   -s 4 -d results/init   && ./bin/sim_seq -t 100 -s 4 -d results/final
python3 scripts/plot_fields.py results/init results/final results/fig_fields.png
```
Output of each run: time of setup / loop / total, computation and communication time (max over ranks),
and for each field a hash, sum and maximum. Reference values of the sequential program (development machine,
x86-64, GCC): heat max 0.8935, contamination max 0.9341, pressure max 111.7 kPa, min -204.5 kPa.

## Model (assumptions; constants live in `src/common.h`)
- Heat: `T' = 0.999 * (K_h * T)`, `K_h = [0 .2 0; .2 .2 .2; 0 .2 0]`.
- Contamination: up-wind advection (wind east/south) + diffusion + decay 0.9995; weights `[0 .2 0; .3 .3 .1; 0 .1 0]`, sum 1.
- Shock wave: damped 2-D wave equation `P' = 0.998 (2P - Pprev + 0.25 * Laplacian(P))`, zero initial velocity.
- Initial: fireball radius `66 * W^0.4 m` (~2 km); heat/contamination Gaussians; shock = 500 kPa ring at the fireball edge (the CSV).
- Zero boundary outside the map; `float`; `|v| < 1e-12` flushed to 0.
If Lab 3 used other constants, change them in `make_params()` / the `*_initial()` functions only.

## Notes
- Strip decomposition, 1 or more ghost rows, one packed message per neighbour per exchange.
- Every MPI call is made by the master thread (`MPI_THREAD_FUNNELED`).
- `-ffp-contract=off` is required for bit-identical results between versions.
- Submission: `Lab_4_<StudentID>.zip` containing the files above (no binaries needed).
