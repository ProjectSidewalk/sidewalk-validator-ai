#!/bin/bash
#SBATCH --job-name=sva-mly-shadow
#SBATCH --account=makelab
#SBATCH --partition=ckpt-all
#SBATCH --gpus=1
#SBATCH --constraint=a40|l40|l40s|a100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
# Mapillary shadow scoring (analysis/mapillary_shadow.py): cut the served crops (rig frame, untilted, exactly as
# sidewalk-ai-api renders coord_frame=rig) and the levelled counterfactual crops from the staged store copy with
# analysis/ai_labels_eval.py crops, then score both with each type's round-3 best checkpoint. Resumable: crops resume
# from their manifest.csv, scoring reruns. Submit from the repo root of a checkout with the Depth-Anything-V2
# submodule and depth_anything_v2_metric_vkitti_vitb.pth in place.
#   RUN=/gscratch/makelab/jfroehli/mapillary-shadow-2026-12 STORE=/gscratch/makelab/jfroehli/pano-stage/mapillary-shadow \
#     sbatch analysis/mapillary_shadow.slurm
set -uo pipefail
RUN="${RUN:?set RUN to the run directory holding labels.csv and labels_levelled.csv}"
STORE="${STORE:?set STORE to the staged pano store copy}"
CKPTS="${CKPTS:-/gscratch/makelab/jfroehli/sidewalk-validator-ai/retrain-2026-10}"
module load conda
eval "$(conda shell.bash hook)"
conda activate /gscratch/makelab/jfroehli/envs/sidewalk-validator-ai
export HF_HOME=/gscratch/makelab/jfroehli/hf_cache HF_HUB_OFFLINE=1
[ -f "$STORE/.pano-store" ] || { echo "no marker in $STORE: staging not verified" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git log -1 --format='code commit %H'
python -u analysis/ai_labels_eval.py crops --labels "$RUN/labels.csv" --pano-store "$STORE" --out "$RUN" || exit 1
mkdir -p "$RUN/levelled"
python -u analysis/ai_labels_eval.py crops --labels "$RUN/labels_levelled.csv" --pano-store "$STORE" \
  --out "$RUN/levelled" --level-with-pose || exit 1
python -u analysis/mapillary_shadow.py score --run "$RUN" --checkpoints "$CKPTS" || exit 1
python -u analysis/mapillary_shadow.py score --run "$RUN" --manifest levelled/manifest.csv \
  --out levelled/predictions.csv --checkpoints "$CKPTS" || exit 1
echo "done: $(wc -l < "$RUN/predictions.csv") served rows, $(wc -l < "$RUN/levelled/predictions.csv") levelled rows"
