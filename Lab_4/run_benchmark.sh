#!/usr/bin/env bash
# run_benchmark.sh -- runtime comparison of sequential / synchronous / asynchronous versions.
# Everything is appended to results/results.csv, then run:  python3 scripts/analyze.py
#
# Single machine (processes oversubscribed on the local cores):
#     NP_LIST="1 2 4" THREADS_LIST="1 2 4" ./run_benchmark.sh
# Several machines (one MPI process per machine, OpenMP threads inside, hosts.txt on every node):
#     HOSTFILE=hosts.txt PPN=1 NP_LIST="1 2 3" THREADS_LIST="4" ./run_benchmark.sh
# Options (environment variables):  N=4000  ITERS=100  REPS=5  G_LIST="1 2 4 8"  CSV=data/initial_shockwave.csv
set -uo pipefail
cd "$(dirname "$0")"
N="${N:-4000}"; ITERS="${ITERS:-100}"; REPS="${REPS:-5}"
NP_LIST="${NP_LIST:-1 2 4}"; THREADS_LIST="${THREADS_LIST:-1 2 4}"; G_LIST="${G_LIST:-1 2 4 8}"
CSV="${CSV:-data/initial_shockwave.csv}"
OUT="${OUT:-results/results.csv}"
HOSTFILE="${HOSTFILE:-}"; PPN="${PPN:-1}"
mkdir -p results

if [ -n "$HOSTFILE" ]; then LAUNCH="mpirun --hostfile $HOSTFILE --map-by ppr:${PPN}:node --bind-to none"
else LAUNCH="mpirun --oversubscribe --bind-to none"; fi   # --bind-to none: let OpenMP threads use all cores

[ -s "$OUT" ] || echo "mode,N,iters,procs,threads,ghost,t_setup,t_loop,t_total,t_comp,t_comm,hash_heat,hash_rad,hash_shock,rep" > "$OUT"

REF=""
record() {  # reads program output on stdin, appends the CSV line, checks the hash against the sequential one
  local rep="$1" line
  line=$(grep '^CSV,' | head -1)
  [ -n "$line" ] || { echo "   !! run failed (no result line)"; return; }
  echo "${line#CSV,},$rep" >> "$OUT"
  local h; h=$(echo "$line" | awk -F, '{print $13","$14","$15}')
  [ -z "$REF" ] && REF="$h"
  [ "$h" = "$REF" ] || echo "   !! HASH MISMATCH against the sequential result"
  echo "   $(echo "$line" | awk -F, '{printf "t_loop=%.3fs  t_total=%.3fs  comp=%.3fs  comm=%.3fs", $9,$10,$11,$12}')"
}

echo "### sequential (baseline)"
for r in $(seq 1 "$REPS"); do
  echo " rep $r"; ./bin/sim_seq -n "$N" -t "$ITERS" -i "$CSV" | record "$r"
done

for P in $NP_LIST; do for T in $THREADS_LIST; do
  for r in $(seq 1 "$REPS"); do
    echo "### sync  P=$P T=$T rep $r"
    $LAUNCH -np "$P" -x OMP_NUM_THREADS="$T" ./bin/mpi_sync  -n "$N" -t "$ITERS" -i "$CSV" | record "$r"
    echo "### async P=$P T=$T G=1 rep $r"
    $LAUNCH -np "$P" -x OMP_NUM_THREADS="$T" ./bin/mpi_async -n "$N" -t "$ITERS" -i "$CSV" -g 1 | record "$r"
  done
done; done

# ghost-depth sweep of the asynchronous version at the largest configuration
PMAX=$(echo $NP_LIST | tr ' ' '\n' | sort -n | tail -1); TMAX=$(echo $THREADS_LIST | tr ' ' '\n' | sort -n | tail -1)
for G in $G_LIST; do
  [ "$G" = "1" ] && continue
  for r in $(seq 1 "$REPS"); do
    echo "### async P=$PMAX T=$TMAX G=$G rep $r"
    $LAUNCH -np "$PMAX" -x OMP_NUM_THREADS="$TMAX" ./bin/mpi_async -n "$N" -t "$ITERS" -i "$CSV" -g "$G" | record "$r"
  done
done
echo "Done -> $OUT   (next: python3 scripts/analyze.py)"
