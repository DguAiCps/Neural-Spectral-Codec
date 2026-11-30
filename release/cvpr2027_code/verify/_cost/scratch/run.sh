#!/bin/bash
# usage: run.sh <out-name> [n_map]   (writes verify/_cost/scratch/<out-name>.json)
N=${2:-10000}
docker exec -w /workspace/Neural-Spectral-Codec/release/cvpr2027_code ring_baseline python3 tools/measure_cost.py --dataset mulran --root /workspace/data/mulran --sequence Sejong01 --encoded verify/_cost/mulran_Sejong01.npz --weights assets/weights/s4.pth --n-map $N --out verify/_cost/scratch/$1.json > /dev/null || exit 1
python3 -c "import sys,json; d=json.load(open('verify/_cost/scratch/$1.json')); print('$1', {k:v['mean'] for k,v in d['ms'].items()}, d['check'], d['resident_mb'])"
