#!/bin/bash
# End-to-end check, step 2: refine + evaluate the raw-encoded sequences with each released seed (not shipped).
set -e
cd release/cvpr2027_code
for s in 4 5 6; do
  flock /tmp/nsd_native_reproduction_gpu0.lock python3 tools/refine.py --inputs verify/_e2e/encoded --weights assets/weights/s$s.pth --out verify/_e2e/refined_s$s > /dev/null
  flock /tmp/nsd_native_reproduction_gpu0.lock python3 tools/evaluate.py match --inputs verify/_e2e/refined_s$s --out verify/_e2e/run_s$s > verify/_e2e/match_s$s.log
done
