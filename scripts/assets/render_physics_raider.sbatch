#!/usr/bin/env bash
#SBATCH --job-name=flygym-physics-assets
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=viz
#SBATCH --gres=gpu:a40:1
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum -c input-sha256.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
py="${FLYGYM_RENDER_PYTHON:?Set FLYGYM_RENDER_PYTHON to the Raider FlyGym interpreter}"
"$py" -c 'import mujoco; assert mujoco.__version__ == "4.0.1"'
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
"$py" render_physics_evidence.py "$@" --output "render-${SLURM_JOB_ID}"
