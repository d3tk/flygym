#!/bin/bash
#SBATCH --job-name=flygym-matched-vision
#SBATCH --account=odefn5169cyfz
#SBATCH --partition=general
#SBATCH --qos=frontier
#SBATCH --constraint=viz
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --exclusive
#SBATCH --time=02:00:00
set -euo pipefail
unset DISPLAY
cd "$SLURM_SUBMIT_DIR"
sha256sum -c input-sha256.txt >/dev/null
: "${TRAJECTORY_DIR:?Directory containing the validated replay and scene}"
: "${LIGHTING:?daylight, dusk, kitchen-on or kitchen-off}"
: "${MUJOCO312_SITE:?Directory containing the isolated MuJoCo 4.0.1 Python 3.12 packages}"

sim=/p/work1/declank/flygym-mujoco4-validation-7982997
e2e=/p/work1/declank/flygym-flyvis-e2e-401
python="$e2e/.venv/bin/python"
export PYTHONPATH="$MUJOCO312_SITE:$PWD:$sim/src"
export FLYVIS_ROOT_DIR="$e2e/pretrained"
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
checkpoint="$FLYVIS_ROOT_DIR/results/flow/0000/000"
replay="$TRAJECTORY_DIR/replay.npz"
alt=()
if [[ -n "${NATURAL_1:-}" || -n "${NATURAL_2:-}" ]]; then
    : "${NATURAL_1:?Provide two naturalistic replay files}"
    : "${NATURAL_2:?Provide two naturalistic replay files}"
    alt=(--natural-replay "$NATURAL_1" --natural-replay "$NATURAL_2")
fi
root="$PWD/vision-results/$SLURM_JOB_ID"
mkdir -p "$root"
case_args=()
if [[ -n "${PREVIEW_FRAMES:-}" ]]; then
    case_args=(--preview-frames "$PREVIEW_FRAMES" --levels 2048)
fi
variants=(0 256 512 1024 2048)
if [[ "${ABLATION:-0}" == 1 ]]; then
    case_args=(--ablate)
    variants=(0 albedo albedo-normal albedo-roughness 512)
fi
"$python" -m scripts.assets.compare_scene_vision "$TRAJECTORY_DIR/scene" "$root/eyes" \
    --replay "$replay" --lighting "$LIGHTING" "${alt[@]}" "${case_args[@]}"
"$python" -m scripts.assets.analyze_scene_vision "$root/eyes" "$root/flyvis" \
    --checkpoint "$checkpoint"

if [[ "${PROFILE_INTEGRATED:-0}" == 1 ]]; then
    reference="${variants[${#variants[@]}-1]}"
    matched=()
    for collider in interactive decorative; do
        flags=()
        if [[ "$collider" == decorative ]]; then flags=(--no-asset-collisions); fi
        for mode in physics render eye; do
            "$python" -m scripts.assets.benchmark_integrated "$replay" "$root/$mode-$collider.json" \
                --mode "$mode" --scene "$root/eyes/$reference" "${flags[@]}"
        done
        for variant in "${variants[@]}"; do
            profile="$root/full-$variant-$collider.json"
            "$python" -m scripts.assets.benchmark_integrated "$replay" "$profile" \
                --mode full --checkpoint "$checkpoint" --scene "$root/eyes/$variant" "${flags[@]}"
            matched+=("$profile")
        done
    done
    for mode in physics render eye full; do
        "$python" -m scripts.assets.benchmark_integrated "$replay" "$root/$mode-flat-ground.json" \
            --mode "$mode" --checkpoint "$checkpoint"
    done
    "$python" -m scripts.assets.plot_vision_cost "$root/flyvis/summary.json" \
        "$root/vision-cost.png" "${matched[@]}"
fi
