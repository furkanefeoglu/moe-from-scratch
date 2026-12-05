#!/usr/bin/env bash
# All four experiments + analysis. Same steps, batch size and data for every run.
set -e
STEPS=${STEPS:-3000}
OUT=${OUT:-runs}

python train.py --name dense          --max_steps $STEPS --out_dir $OUT
python train.py --name moe_top1       --max_steps $STEPS --out_dir $OUT --n_experts 8 --top_k 1
python train.py --name moe_top2       --max_steps $STEPS --out_dir $OUT --n_experts 8 --top_k 2
python train.py --name moe_top1_noaux --max_steps $STEPS --out_dir $OUT --n_experts 8 --top_k 1 --aux_coef 0
python analyze.py --run_dir $OUT
