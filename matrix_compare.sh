#!/bin/bash
set -e
source env.sh
export FAST=1
lane() {
  export CUDA_VISIBLE_DEVICES=$1
  while tmux list-windows -t patchdec-v2 -F '#{window_name}'|grep -qx "$2"; do sleep 10; done
  d="runs/$3"
  test -s "$d/matrix.pred.jsonl" || python -u generate.py "$d" matrix >> "$d/gen.log" 2>&1
  python score.py "$d" matrix >> "$d/score.log" 2>&1
}
lane 0 fair V1matched &
a=$!
lane 1 ref focus_domainFull &
b=$!
wait "$a"
wait "$b"
python report.py
