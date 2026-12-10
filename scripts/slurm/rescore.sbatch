#!/bin/bash
# Run one rescoring model over a run directory, on the GPU SLURM gave us.
#
#   sbatch --gres=gpu:1 --export=ALL,ORTHOBINDER_RUN=runs/demo,ORTHOBINDER_MODEL=boltz2 \
#       scripts/slurm/rescore.sbatch
#
# The job plans and executes; the merge happens afterwards, on any node:
#   python -m orthobinder.cli merge runs/demo --model boltz2
#SBATCH --job-name=orthobinder-rescore
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --nice=100
#SBATCH --output=logs/rescore_%j.out
#SBATCH --error=logs/rescore_%j.err

set -uo pipefail

ORTHOBINDER_SRC=${ORTHOBINDER_SRC:-$PWD/src}
ORTHOBINDER_PYTHON=${ORTHOBINDER_PYTHON:-python3}
ORTHOBINDER_RUN=${ORTHOBINDER_RUN:?set ORTHOBINDER_RUN to the run directory}
ORTHOBINDER_MODEL=${ORTHOBINDER_MODEL:-boltz2}
ORTHOBINDER_TOP=${ORTHOBINDER_TOP:-1}
ORTHOBINDER_SEEDS=${ORTHOBINDER_SEEDS:-1}
export PYTHONPATH="$ORTHOBINDER_SRC"

# SLURM restricts the visible devices; plan for exactly that one card so the
# scheduler does not shard a job onto a GPU we were not given.
GPUS=${CUDA_VISIBLE_DEVICES:-0}

echo "host=$(hostname)  date=$(date)"
echo "run=$ORTHOBINDER_RUN model=$ORTHOBINDER_MODEL gpus=$GPUS"

"$ORTHOBINDER_PYTHON" -m orthobinder.cli rescore "$ORTHOBINDER_RUN" \
    --model "$ORTHOBINDER_MODEL" --top "$ORTHOBINDER_TOP" --seeds "$ORTHOBINDER_SEEDS" \
    --gpus "$GPUS" --execute
echo "rescore exit=$?"

echo "=== merge ==="
"$ORTHOBINDER_PYTHON" -m orthobinder.cli merge "$ORTHOBINDER_RUN" --model "$ORTHOBINDER_MODEL"
echo "=== done ==="
