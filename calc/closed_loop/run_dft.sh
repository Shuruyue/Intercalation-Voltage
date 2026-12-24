#!/bin/bash
# Run calc/closed_loop/dft_closed_loop.py with MPI for each key given, one after the other (skips keys already done).
# A failed key does not stop the others; the script then ends with exit code 1.
# Linux or WSL, in the GPAW environment of environment-dft.yml (activate it first):
#   bash calc/closed_loop/run_dft.sh [-n ranks] [-m relax|single] key1 key2 ...
set -u
RANKS=8; MODE=relax
while getopts "n:m:" o; do case $o in n) RANKS=$OPTARG;; m) MODE=$OPTARG;; *) exit 2;; esac; done
shift $((OPTIND - 1))
HERE="$(cd "$(dirname "$0")" && pwd)"
python -c "import gpaw" 2>/dev/null || { echo "GPAW not found: activate the environment of environment-dft.yml"; exit 1; }
export OMP_NUM_THREADS=1
export GPAW_MPI_BACKEND=cgpaw  # MPI without the gpaw launcher, which would parse --mode itself
ROOT_FLAG=""; [ "$(id -u)" = 0 ] && ROOT_FLAG="--allow-run-as-root"
mkdir -p "$HERE/dft"
failed=0
for key in "$@"; do
  if [ -f "$HERE/dft/$key.json" ]; then echo "skip $key (done)"; continue; fi
  echo "start $key $(date -u +%FT%TZ)"
  mpiexec $ROOT_FLAG -n "$RANKS" python "$HERE/dft_closed_loop.py" "$key" --mode "$MODE" > "$HERE/dft/log_$key.out" 2>&1
  rc=$?  # before the echo, whose $(date) would replace it
  echo "end $key $(date -u +%FT%TZ) exit $rc"
  [ "$rc" = 0 ] || failed=1
done
exit $failed
