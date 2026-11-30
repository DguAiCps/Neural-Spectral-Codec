#!/bin/bash
# Training from raw scans with the shipped CLI (not shipped). Container, repo root.
set -e
cd release/cvpr2027_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=/workspace/data; O=verify/_train/encoded; mkdir -p $O verify/_train/logs
enc() { python3 tools/encode_sequence.py --reference-poses --dataset $1 --root $2 --sequence $3 --out $O/$1_$3.npz > verify/_train/logs/$1_$3.log 2>&1; echo "$1_$3 done"; }
for s in 01 02 05 06; do enc kitti $D/kitti/dataset $s & done
for s in Bridge01 Bridge02 Bridge03 Bridge04; do enc helipr $D/helipr $s & done
wait
flock /tmp/nsd_native_reproduction_gpu0.lock python3 tools/train.py --inputs $O --seed 4 --out verify/_train/s4_retrained.pth
