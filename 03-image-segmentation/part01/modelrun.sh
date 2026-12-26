#!/bin/sh

#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J idlcv-segmentation
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -W 12:00
#BSUB -o modelrun.%J.out
#BSUB -e modelrun.%J.err

set -eu

cd "${PROJECT_DIR:-$PWD}"
if [ ! -f train.py ] || [ ! -f visualize_data.py ]; then
    echo "Submit from 03-image-segmentation/part01 or set PROJECT_DIR to its absolute path." >&2
    exit 1
fi

# Use the already activated course environment, or an explicitly supplied one.
if [ -n "${ENVIRONMENT:-}" ]; then
    . "$ENVIRONMENT"
fi
python -c "import torch, torchvision, numpy, PIL, matplotlib"

if [ -z "${DATA_ROOT:-}" ] && [ -d ../../datasets/PH2_Dataset_images ] && [ -d ../../datasets/DRIVE ]; then
    DATA_ROOT=../../datasets
fi
DATA_ROOT="${DATA_ROOT:-/dtu/datasets1/02516}"
RUN_DIR="${RUN_DIR:-runs/part1_${LSB_JOBID:-$(date +%Y%m%d_%H%M%S)}}"
mkdir -p "$(dirname "$RUN_DIR")"
# Exclusive directory creation stops accidental reuse of an experiment run.
mkdir "$RUN_DIR"
echo "Saving this run to $RUN_DIR"
python -u visualize_data.py \
    --data-root "$DATA_ROOT" \
    --size 128 \
    --split-seed 42 \
    --output-dir "$RUN_DIR/visualizations"

for dataset in PH2 DRIVE
do
    for model in encdec unet
    do
        for loss in bce focal weighted_bce
        do
            dataset_lower=$(printf '%s' "$dataset" | tr '[:upper:]' '[:lower:]')
            python -u train.py \
                --dataset "$dataset" \
                --model "$model" \
                --loss "$loss" \
                --size 128 \
                --batch-size 6 \
                --epochs 20 \
                --lr 1e-3 \
                --split-seed 42 \
                --seed 42 \
                --num-workers 0 \
                --num-threads 4 \
                --data-root "$DATA_ROOT" \
                --checkpoint "$RUN_DIR/${dataset_lower}_${model}_${loss}.pth"
        done
    done
done

python plot_results.py --records-dir "$RUN_DIR" --output-dir "$RUN_DIR/report"
