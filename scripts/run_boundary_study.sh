#!/bin/bash
# 端への束縛と収束の確認（2026-12-07）。4 本の列を並列に流す。
# 使い方: bash scripts/run_boundary_study.sh   （ログは results/logs/boundary_*.log）
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p results/logs

# 1) gE=1, U=20 の χ 収束（L=7）
( $PY scripts/dmrg_baryon.py --L 7 --gE 1 --U 20 --chi 300 500 --vac ) > results/logs/boundary_q1.log 2>&1 &
# 2) gE=2, U=20 のサイズ依存性
( for L in 7 9 11; do $PY scripts/dmrg_baryon.py --L $L --gE 2 --U 20 --chi 300 --vac; done ) > results/logs/boundary_q2.log 2>&1 &
# 3) gE=2, U=0 のサイズ依存性
( for L in 7 9 11; do $PY scripts/dmrg_baryon.py --L $L --gE 2 --U 0 --chi 300 --vac; done ) > results/logs/boundary_q3.log 2>&1 &
# 4) L=11 で中央ポテンシャル κ をかけたバルク質量
( for U in 20 0; do $PY scripts/dmrg_baryon.py --L 11 --gE 2 --U $U --kappa 0.25 0.5 1.0 --chi 300 --vac; done ) > results/logs/boundary_q4.log 2>&1 &
wait
