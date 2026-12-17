#!/bin/bash
set -e
source env.sh
until test -s runs/focus_domainFull/test_cases.pred.jsonl && ! pgrep -f '^.*[/]python -u generate.py runs/(matched_domainCompact|focus_domainFull)' >/dev/null; do sleep 15; done
export CUDA_VISIBLE_DEVICES=1 FAST=1
python -u generate.py runs/focus_domainFull original_test >>runs/focus_domainFull/gen.log 2>&1
python -u generate.py runs/V1matched original_test >>runs/V1matched/gen.log 2>&1
python score.py runs/focus_domainFull original_test --rich
python score.py runs/V1matched original_test --rich
