#!/usr/bin/env python3
"""Write the 8 training sequences in the shared per-sequence format from the reference training caches (not shipped).

    docker exec -w /workspace/Neural-Spectral-Codec ring_baseline python3 release/cvpr2027_code/verify/dump_train_inputs.py OUT_DIR

poses = poses_gt = the training cache poses (dataset reference poses); KITTI adds lidar_to_pose = calib Tr.
"""
import json
import sys
from pathlib import Path

import numpy as np

import _reference as R
from verify_train_inputs import kitti_tr


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for seq in R.S.TRAIN:
        name = seq.replace("/", "_")
        audit = json.loads((R.P.recal.OUT / "train_inputs" / (name + ".json")).read_text())["audit"]
        cache_path, spec_path = [R.REPO / p for p in audit["inputs"]]
        cache = np.load(cache_path)
        with np.load(spec_path) as s:
            z = s["sk_re"][:, :, :8].astype(np.float32) + 1j * s["sk_im"][:, :, :8].astype(np.float32)
        extra = dict(lidar_to_pose=kitti_tr(seq)) if seq.startswith("kitti/") else {}
        np.savez(out / f"{name}.npz", scan_ids=cache["scan_ids"], timestamps=cache["timestamps"], poses=cache["poses"],
                 poses_gt=cache["poses"], d=cache["descriptors"], z=z.astype(np.complex64), **extra)
        print(name, len(z))


if __name__ == "__main__":
    main()
