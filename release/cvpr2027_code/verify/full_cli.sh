#!/bin/bash
# Full 46-sequence run of the shipped CLI on reference-cache inputs (not shipped). Container, repo root.
# usage: full_cli.sh TAG WEIGHTS...   (one weights file per seed)
set -e
cd release/cvpr2027_code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tag=$1; shift; runs=()
for w in "$@"; do s=$(basename $w .pth)
  flock /tmp/nsd_native_reproduction_gpu0.lock python3 tools/refine.py --inputs verify/_full/encoded --weights $w --out verify/_full/refined_${tag}_$s > verify/_full/refine_${tag}_$s.log
  flock /tmp/nsd_native_reproduction_gpu0.lock python3 tools/evaluate.py match --inputs verify/_full/refined_${tag}_$s --out verify/_full/run_${tag}_$s > verify/_full/match_${tag}_$s.log
  rm -rf verify/_full/refined_${tag}_$s
  runs+=(verify/_full/run_${tag}_$s)
done
python3 tools/evaluate.py summarize "${runs[@]}"
