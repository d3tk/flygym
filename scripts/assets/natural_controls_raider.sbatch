#!/bin/bash
#SBATCH --job-name=flygym-natural-controls
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --array=2-3%2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c input-sha256.txt >/dev/null
: "${TRAJECTORY_DIR:?Validated canonical trajectory directory}"
base=/p/work1/declank
sim="$base/flygym-mujoco4-validation-7982997"
source="$base/flygym-procedural-templates/run-2649765/previews/${TRAJECTORY_DIR##*/}"
library="$base/flygym-physics-delivery-20261118/assets"
export PYTHONPATH="$PWD:$sim/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
out="$PWD/natural-$SLURM_ARRAY_JOB_ID/route-$SLURM_ARRAY_TASK_ID"
"$sim/.venv/bin/python" -m scripts.assets.validate_trajectory \
    "$source" "$library" "$out" --route-seed "$SLURM_ARRAY_TASK_ID"
cmp "$TRAJECTORY_DIR/scene/scene.xml" "$out/scene/scene.xml"
