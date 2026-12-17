#!/bin/bash
source env.sh
while ! test -s data/mini.jsonl; do sleep 2; done
run_fit() {
  test -s runs/fit$1/train.json || CUDA_VISIBLE_DEVICES=$2 python -u sft.py runs/fit$1 >runs/fit$1/train.log 2>&1
}
run_fit 0 0 &
run_fit 16 1
run_fit 64 1
wait
