#!/bin/bash
set -e
source env.sh
# Wait for the GPU generation workers to exit before running a read-only V1 comparison.
while pgrep -f '^.*[/]python -u generate.py runs/(matched_domainCompact|focus_domainFull)' >/dev/null || ! test -s runs/focus_domainFull/test_cases.pred.jsonl; do sleep 15; done
export CUDA_VISIBLE_DEVICES=0 FAST=1
python generate.py runs/V1matched legacy24 test_cases
python score.py runs/V1matched legacy24 test_cases --rich
python infer.py runs/matched_domainCompact ../PatchDecCodex/example/before.asm ../PatchDecCodex/example/after.asm --out example_prediction
python infer.py runs/focus_domainFull ../PatchDecCodex/example/before.asm ../PatchDecCodex/example/after.asm --out example_full
