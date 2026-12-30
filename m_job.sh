#!/bin/bash

#PBS -N speaker_verification
#PBS -q gpu_long
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1:scratch_local=10gb
#PBS -l walltime=48:00:00
#PBS -j oe

set -e

cd /storage/brno2/home/xkukht01/projects/DP

module load python/3.10.4-gcc-8.3.0-ovkjwzd
source .venv/bin/activate

export TMPDIR="$SCRATCHDIR"
export WESPEAKER_HOME=/storage/brno2/home/xkukht01/models/wespeaker
export HF_HOME=/storage/brno2/home/xkukht01/models/huggingface
export TORCH_HOME=/storage/brno2/home/xkukht01/models/torch

nvidia-smi

python -u -m scripts.veri_one_to_custom_diarization \
    -f /storage/brno2/home/xkukht01/datasets/mixing_log.csv \
    -t /storage/brno2/home/xkukht01/results \
    -d /storage/brno2/home/xkukht01/datasets/wav \
    -g cuda:0