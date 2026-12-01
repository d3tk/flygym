#!/bin/bash
# Run inside an allocated NVIDIA GPU job; environments are independent of FlyGym.
set -euo pipefail
: "${APPLE_WORK:?Set APPLE_WORK to the staged apple pipeline directory}"
: "${FLYGYM_PYTHON:?Set FLYGYM_PYTHON to the absolute FlyGym environment Python path}"
cd "$APPLE_WORK"
export PATH="$APPLE_WORK/reconstruction-env/bin:$PATH"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
python scripts/assets/prepare_multiview.py source/multiview --output training-${SLURM_JOB_ID}
ns-train nerfacto --data "training-${SLURM_JOB_ID}" \
  --output-dir "nerf-${SLURM_JOB_ID}" --experiment-name apple --timestamp run \
  --vis tensorboard --max-num-iterations 6000 --steps-per-save 5000 \
  --steps-per-eval-image 30000 --steps-per-eval-all-images 30000 \
  --pipeline.model.implementation torch \
  --pipeline.model.camera-optimizer.mode off --pipeline.model.appearance-embed-dim 0 \
  --pipeline.model.num-proposal-samples-per-ray 64 32 \
  --pipeline.model.num-nerf-samples-per-ray 32 \
  --pipeline.model.background-color white \
  --pipeline.datamanager.train-num-rays-per-batch 2048 \
  nerfstudio-data --downscale-factor 1 --orientation-method none --center-method none
config="nerf-${SLURM_JOB_ID}/apple/nerfacto/run/config.yml"
ns-eval --load-config "$config" --output-path "nerf-${SLURM_JOB_ID}/eval.json"
ns-export tsdf --load-config "$config" --output-dir "mesh-${SLURM_JOB_ID}" \
  --downscale-factor 2 --resolution 256 256 256 --batch-size 2 \
  --bounding-box-min -.3 -.1 -.3 --bounding-box-max .3 .5 .3 \
  --target-num-faces 20000 --num-pixels-per-side 1024 --texture-method nerf
python scripts/assets/check_apple_export.py "mesh-${SLURM_JOB_ID}"
python - <<'PY' 
import json,os,pathlib
root=pathlib.Path('mesh-'+os.environ['SLURM_JOB_ID'])
spec={'name':'synthetic_apple','kind':'synthetic_reconstruction','license':'CC0-1.0',
      'source_url':'https://huggingface.co/datasets/dxgl/multiview-datasets',
      'mesh':'mesh.obj','mesh_up_axis':'Y','keep_largest_component':True,'maps':{'rgb':'material_0.png'},'width_mm':100,'mass_kg':.18,
      'friction':[.8,.005,.0001],'semantics':['fruit','odor-associated','ground-supported'],
      'extraction':{'method':'Nerfstudio TSDF of NeRF-predicted depth','bounding_box_min':[-.3,-.1,-.3],'bounding_box_max':[.3,.5,.3]},
      'physics_basis':'Assumed 100 mm width, 180 g mass and friction; not recovered by reconstruction',
      'texture_basis':'Baked NeRF radiance from already-lit synthetic views; not recovered albedo. No normal/roughness map inferred.'}
(root/'spec.json').write_text(json.dumps(spec,indent=2))
PY
./tools-env/bin/python scripts/assets/import_mesh.py "mesh-${SLURM_JOB_ID}/spec.json" --output "reconstructed-${SLURM_JOB_ID}"
"$FLYGYM_PYTHON" scripts/assets/validate_asset.py "reconstructed-${SLURM_JOB_ID}" --output "reconstructed-validation-${SLURM_JOB_ID}"
