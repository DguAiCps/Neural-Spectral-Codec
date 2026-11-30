#!/bin/bash
# 시험46 전체 재정렬 재실행: 첫 실행에서 cudaMalloc OOM으로 원장 없이 끝난(rc=0으로 기록된) 6개 시퀀스. GPU 2·3에 2개씩 4작업자.
cd /workspace/Neural-Spectral-Codec
L=logs/ringsharp_rerank_all_20261118
R=results/pdv2_ringsharp_rerank_all_20261118/ledgers
w=$1
case $w in
  0) G=2; SEQS="helipr/KAIST06 mcd/tuhh_day_03";;
  1) G=2; SEQS="helipr/Riverside06";;
  2) G=3; SEQS="nclt/2012-05-11 nclt/2012-11-04";;
  3) G=3; SEQS="nclt/2012-03-17";;
esac
for s in $SEQS; do
  n=$(echo $s | tr / _)
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G python3 scripts/_ringsharp_rerank_all_20261118.py test --seq $s --seeds 1 2 3 > $L/retry_$n.log 2>&1
  rc=$?; ok=1; for k in s1 s2 s3; do for v in n1000 all; do [ -f $R/$k/$v/dump_ringsharp_$n.npz ] || ok=0; done; done
  grep -q "out of memory\|Traceback" $L/retry_$n.log && ok=0
  echo "$(date +%F_%T) retry w$w $s rc=$rc ledgers_ok=$ok" >> $L/driver.log
done
echo "$(date +%F_%T) retry w$w END" >> $L/driver.log
