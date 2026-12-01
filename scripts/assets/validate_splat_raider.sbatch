#!/bin/bash -l
#SBATCH --job-name=flygym-apple-splat-surface
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=viz
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --exclusive
#SBATCH --time=00:25:00
set -euo pipefail
unset DISPLAY
cd "$SLURM_SUBMIT_DIR"
: "${SPLAT_RESULT:?Trained Splatfacto result directory}"
: "${FLYGYM_CODE:?Staged FlyGym asset tools directory}"
module load cuda/cuda-12.4
export CUDA_HOME=/p/app/cuda/cuda-12.4
apple=/p/work1/declank/flygym-apple-pipeline
sim=/p/work1/declank/flygym-mujoco4-validation-7982997
export PATH="$apple/reconstruction-env/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=6 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4 MUJOCO_GL=egl
export PYTHONPATH="$FLYGYM_CODE:$sim/src"

nvcc --version
ninja --version
res="$SPLAT_RESULT"
if [[ ! -s "$res/tsdf/mesh-metrics.json" ]]; then
    python "$FLYGYM_CODE/scripts/assets/export_splat_mesh.py" \
        "$res/apple/splatfacto/run/config.yml" "$res/tsdf"
fi
if [[ ! -s "$res/baked/spec.json" ]]; then
    python "$FLYGYM_CODE/scripts/assets/bake_splat_asset.py" "$res/tsdf/mesh.ply" "$res/baked"
fi
"$apple/tools-env/bin/python" "$FLYGYM_CODE/scripts/assets/import_mesh.py" \
    "$res/baked/spec.json" --output "$res/asset-$SLURM_JOB_ID"
"$sim/.venv/bin/python" "$FLYGYM_CODE/scripts/assets/validate_asset.py" \
    "$res/asset-$SLURM_JOB_ID" --output "$res/validation-$SLURM_JOB_ID"
