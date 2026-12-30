#!/bin/bash

#PBS -N speaker_verification
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1
#PBS -l walltime=12:00:00
#PBS -j oe

set -e

cd "$PBS_O_WORKDIR"

module load python/3.10.4-gcc-8.3.0-ovkjwzd
source .venv/bin/activate

nvidia-smi

python -u -m scripts.veri_one_to_custom_diarization \
    -f /storage/brno2/home/xkukht01/datasets/mixing_log.csv \
    -t /storage/brno2/home/xkukht01/results \
    -d /storage/brno2/home/xkukht01/datasets/wav \
    -g cuda:0