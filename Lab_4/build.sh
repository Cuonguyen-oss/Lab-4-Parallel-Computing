#!/usr/bin/env bash
# build.sh -- compiles every program of Lab 4 into ./bin and creates the initial shock-wave CSV if missing.
#   ./build.sh                 default (-O3)
#   OPT="-O3 -march=native" ./build.sh   (only if ALL nodes of the cluster have the same CPU type)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin results data

OPT="${OPT:--O3}"
# -ffp-contract=off : no fused multiply-add, so every version gives bit-identical numbers (hash check)
CFLAGS="-std=gnu11 $OPT -ffp-contract=off -Wall -Wextra"

echo "[1/4] gen_initial   (initial shock-wave generator)"
gcc $CFLAGS -Wno-unknown-pragmas -o bin/gen_initial src/gen_initial.c -lm

echo "[2/4] sim_seq       (version 1: sequential)"
gcc $CFLAGS -Wno-unknown-pragmas -o bin/sim_seq src/sim_seq.c -lm

if ! command -v mpicc >/dev/null 2>&1; then
  echo "ERROR: mpicc not found. Install Open MPI first, e.g.  sudo apt install openmpi-bin libopenmpi-dev" >&2
  exit 1
fi
echo "[3/4] mpi_sync      (version 2: synchronous, MPI + OpenMP)"
mpicc $CFLAGS -fopenmp -o bin/mpi_sync  src/mpi_sync.c  -lm
echo "[4/4] mpi_async     (version 3: asynchronous, MPI + OpenMP)"
mpicc $CFLAGS -fopenmp -o bin/mpi_async src/mpi_async.c -lm

if [ ! -s data/initial_shockwave.csv ]; then
  echo "creating data/initial_shockwave.csv (4000 x 4000) ..."
  ./bin/gen_initial 4000 data/initial_shockwave.csv
fi
echo "Build finished. Binaries are in ./bin"
