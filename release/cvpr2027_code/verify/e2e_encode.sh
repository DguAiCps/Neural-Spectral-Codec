#!/bin/bash
# End-to-end check, step 1: encode raw test sequences with our own KISS-ICP (not shipped). Run in the container from the repo root.
cd release/cvpr2027_code
D=/workspace/data
run() { ds=$1; root=$2; seq=$3; name=${ds}_${seq}
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tools/encode_sequence.py --dataset $ds --root $root --sequence $seq \
    --out verify/_e2e/encoded/$name.npz > verify/_e2e/logs/$name.log 2>&1; echo "$name exit $?"; }
run kitti $D/kitti/dataset 00 &
run helipr $D/helipr Town01 &
run helipr $D/helipr KAIST05 &
run mulran $D/mulran DCC01 &
run nclt $D/nclt 2012-01-08 &
run mcd $D/mcd_extracted kth_day_06 &
wait
