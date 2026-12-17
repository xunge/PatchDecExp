#!/bin/bash
until (( $(date +%s) > $(cat started)+28800 )) || test -e reports/done.json; do
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> logs/gpu.csv
  sleep 15
done
