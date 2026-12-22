#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -m scripts.check_checkpoint
python -m scripts.check_predict
python -m scripts.check_llamacpp
echo 'Code checks passed. No package, model or runtime was downloaded or installed.'
echo 'Next: place eligible-models/Qwen3.5-9B-Q4_K_M.gguf and runtime/ (see README.md), then run: python predict.py --input cases.csv --output predictions.csv'
