#!/usr/bin/env bash
#SBATCH --job-name=cfk-opencourant-doe
#SBATCH --output=logs/cfk_%A_%a.out
#SBATCH --error=logs/cfk_%A_%a.err
#SBATCH --array=0-79%16
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00

set -euo pipefail

# Production HPC Slurm job-array template for running generated OpenCourant decks.
# Usage:
#   uv run cfk generate --config configs/doe_full.yaml --output-dir runs/doe_full
#   sbatch configs/slurm_array.sh runs/doe_full

DOE_DIR="${1:-runs/doe_full}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENRADIOSS_PATH="${OPENRADIOSS_PATH:-/opt/opencourant}"
export RAD_CFG_PATH="${OPENRADIOSS_PATH}/hm_cfg_files"

RUN_DIRS=( "${DOE_DIR}"/run_* )
RUN_DIR="${RUN_DIRS[${SLURM_ARRAY_TASK_ID}]}"

echo "[$(date)] Starting OpenCourant run in ${RUN_DIR} on $(hostname) (${OMP_NUM_THREADS} threads)"
cd "${RUN_DIR}"

"${OPENRADIOSS_PATH}/exec/starter_linux64_gf" -i crashbox_0000.rad -np 1
"${OPENRADIOSS_PATH}/exec/engine_linux64_gf_ompi" -i crashbox_0001.rad -nt "${OMP_NUM_THREADS}"

if command -v th_to_csv >/dev/null 2>&1; then
    th_to_csv crashboxT01
fi

echo "[$(date)] Completed ${RUN_DIR}"
