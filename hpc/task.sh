#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$2" pn.py run --data data --out output --wave "$1" --index "${SLURM_ARRAY_TASK_ID:?}"
