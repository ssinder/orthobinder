#!/bin/bash
# Run one rescoring model over a run directory, on the GPU SLURM gave us.
#
#   sbatch --gres=gpu:1 --export=ALL,ORTHOBIND_RUN=runs/demo,ORTHOBIND_MODEL=boltz2 \
#       scripts/slurm/rescore.sbatch
#
# The job plans and executes; the merge happens afterwards, on any node:
#   python -m orthobind.cli merge runs/demo --model boltz2
#SBATCH --job-name=orthobind-rescore
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --nice=100
#SBATCH --output=logs/rescore_%j.out
#SBATCH --error=logs/rescore_%j.err

set -uo pipefail

ORTHOBIND_SRC=${ORTHOBIND_SRC:-$PWD/src}
ORTHOBIND_PYTHON=${ORTHOBIND_PYTHON:-python3}
ORTHOBIND_RUN=${ORTHOBIND_RUN:?set ORTHOBIND_RUN to the run directory}
ORTHOBIND_MODEL=${ORTHOBIND_MODEL:-boltz2}
ORTHOBIND_TOP=${ORTHOBIND_TOP:-1}
ORTHOBIND_SEEDS=${ORTHOBIND_SEEDS:-1}
export PYTHONPATH="$ORTHOBIND_SRC"

# SLURM restricts the visible devices; plan for exactly that one card so the
# scheduler does not shard a job onto a GPU we were not given.
GPUS=${CUDA_VISIBLE_DEVICES:-0}

echo "host=$(hostname)  date=$(date)"
echo "run=$ORTHOBIND_RUN model=$ORTHOBIND_MODEL gpus=$GPUS"

"$ORTHOBIND_PYTHON" -m orthobind.cli rescore "$ORTHOBIND_RUN" \
    --model "$ORTHOBIND_MODEL" --top "$ORTHOBIND_TOP" --seeds "$ORTHOBIND_SEEDS" \
    --gpus "$GPUS" --execute
echo "rescore exit=$?"

echo "=== merge ==="
"$ORTHOBIND_PYTHON" -m orthobind.cli merge "$ORTHOBIND_RUN" --model "$ORTHOBIND_MODEL"
echo "=== done ==="
