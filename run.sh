#!/usr/bin/env bash
set -euo pipefail
python -m pip install --disable-pip-version-check -q -r requirements.txt
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
torchrun --standalone --nproc_per_node=4 reproduce.py

