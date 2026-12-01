#!/bin/bash -l
#SBATCH --job-name=flygym-apple-splat
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=viz
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --exclusive
#SBATCH --time=00:45:00
set -euo pipefail
unset DISPLAY
module load cuda/cuda-12.4
export CUDA_HOME=/p/app/cuda/cuda-12.4
export MAX_JOBS=6 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4
export PATH="/p/work1/declank/flygym-apple-pipeline/reconstruction-env/bin:$PATH"
data=/p/work1/declank/flygym-apple-pipeline/training-2647807
out="$SLURM_SUBMIT_DIR/splat-${SLURM_JOB_ID}"
mkdir "$out"
sha256sum "$data/transforms.json" "$data/provenance.json" > "$out/input-sha256.txt"
cp /p/work1/declank/flygym-apple-pipeline/reconstruction-freeze.txt "$out/environment.txt"
nvidia-smi > "$out/gpu.txt"
/usr/bin/time -p -o "$out/training-time.txt" ns-train splatfacto --data "$data" \
  --output-dir "$out" --experiment-name apple --timestamp run --vis tensorboard \
  --max-num-iterations 15000 --steps-per-eval-all-images 30000 \
  --pipeline.model.camera-optimizer.mode off --pipeline.model.background-color white \
  --pipeline.model.random-init True --pipeline.model.random-scale 0.65 \
  nerfstudio-data --downscale-factor 1 --orientation-method none --center-method none
config="$out/apple/splatfacto/run/config.yml"
ns-eval --load-config "$config" --output-path "$out/eval.json"
