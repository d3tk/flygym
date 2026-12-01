#!/bin/bash
#SBATCH --job-name=flygym-trajectories
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --array=0-8%3
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c input-sha256.txt >/dev/null
validation=/p/work1/declank/flygym-mujoco4-validation-7982997
templates=/p/work1/declank/flygym-procedural-templates/run-2649765/previews
library=/p/work1/declank/flygym-physics-delivery-20261118/assets
export PYTHONPATH="$PWD:$validation/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
environments=(forest_floor outdoor_waste kitchen)
printf -v scene '%s_seed_%04d' "${environments[SLURM_ARRAY_TASK_ID / 3]}" "$((SLURM_ARRAY_TASK_ID % 3))"
mkdir -p "results-$SLURM_ARRAY_JOB_ID"
"$validation/.venv/bin/python" -m scripts.assets.validate_trajectory \
    "$templates/$scene" "$library" "results-$SLURM_ARRAY_JOB_ID/$scene"
