#!/bin/bash
set -e
source env.sh
until test -s staging/data/stats.json; do sleep 2; done
if test -e reports/rev1/data; then exit 1; fi
mv data reports/rev1/data
mv staging/data data
python extra_data.py >logs/extra2.log
sha256sum data/*.jsonl > data/manifest.sha256
python -m unittest -v test_v2 >logs/final_unit.log 2>&1
python -u quality.py >logs/quality2.log 2>&1 &
FAST=1 python -u manage.py >>logs/manage2.log 2>&1
wait
