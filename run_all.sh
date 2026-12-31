#!/bin/bash
# Reproduces every number, table and figure (about 6 h on two CPU cores).
set -e
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p logs results output/figures
[ -d data/x_all_runs ] || bash get_data.sh
python3 -m pytest -q tests
lane() { for e in "$@"; do echo "$e"; python3 experiments/$e.py > logs/$e.log 2>&1; done; }
lane e01_precision e02_horizon e03_hierarchy e04_storage e05_primacy e06_synthetic e08_letters e09_omniglot e10_fragments e14_ablation htm_search e07_melody e12b_htm & A=$!
lane e11_continual e11c_cl e12_prediction e11b_htm & B=$!
wait $A; wait $B
lane e15_devices e16_joint
lane e13_runtime e17_stream   # timing runs alone
python3 make_figures.py; python3 make_tables.py
