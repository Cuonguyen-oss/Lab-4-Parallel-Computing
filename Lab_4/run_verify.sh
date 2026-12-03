#!/usr/bin/env bash
# run_verify.sh -- correctness check: sequential, synchronous and asynchronous programs must give the SAME
# hashes of the final heat / radiation / shock-wave fields (bit-identical results).
#   N=600 ./run_verify.sh              (default N=600, runs in a few seconds)
#   MPIRUN="mpirun --hostfile hosts.txt --map-by ppr:1:node" ./run_verify.sh   (across machines)
set -uo pipefail
cd "$(dirname "$0")"
N="${N:-600}"; ITERS="${ITERS:-100}"
MPIRUN="${MPIRUN:-mpirun --oversubscribe}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
CSV="data/ic_$N.csv"
[ -s "$CSV" ] || ./bin/gen_initial "$N" "$CSV"

hashes() { awk -F, '/^CSV/{print $13","$14","$15}'; }
ref=$(./bin/sim_seq -n "$N" -t "$ITERS" -i "$CSV" | hashes)
echo "sequential reference hashes: $ref"
bad=0
check() {   # $1 = label, rest = command
  local label="$1"; shift
  local h; h=$("$@" | hashes)
  if [ "$h" = "$ref" ]; then echo "  PASS  $label"; else echo "  FAIL  $label  ($h)"; bad=1; fi
}
for P in 1 2 3 4; do
  check "sync  P=$P"        $MPIRUN -np $P -x OMP_NUM_THREADS ./bin/mpi_sync  -n "$N" -t "$ITERS" -i "$CSV"
  check "async P=$P G=1"    $MPIRUN -np $P -x OMP_NUM_THREADS ./bin/mpi_async -n "$N" -t "$ITERS" -i "$CSV" -g 1
  check "async P=$P G=4"    $MPIRUN -np $P -x OMP_NUM_THREADS ./bin/mpi_async -n "$N" -t "$ITERS" -i "$CSV" -g 4
done
[ $bad -eq 0 ] && echo "ALL VERSIONS AGREE" || { echo "MISMATCH FOUND"; exit 1; }
