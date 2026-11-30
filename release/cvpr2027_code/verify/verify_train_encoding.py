#!/usr/bin/env python3
"""Equivalence of `encode_sequence(..., reference_poses=True)` (training files) against the reference
training caches. Not shipped. Run inside the container from the repo root:

    python3 release/cvpr2027_code/verify/verify_train_encoding.py --seq kitti/06

Compared against
  keyframes, d, poses, timestamps   data/preprocessed_v2/cache_*_<ds>_<seq>.npz (train_multi_dataset caches)
  z                                 results/pdv2_matching_mining_20261014/mining/<ds>_<seq>_spec.npz [:, :, :8]
  lidar_to_pose (KITTI)             calib.txt Tr parsed as in scripts/_pdv2_diffattn_complex_difference.py
Writes release/cvpr2027_code/verify/_out/train_<ds>_<seq>.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from verify_encoding import OUT, REPO, ROOT_OF, compare, encode_sequence, keyframe_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    a = ap.parse_args()
    ds, seq = a.seq.split("/", 1)
    (cache_p,) = sorted((REPO / "data/preprocessed_v2").glob(f"cache_*_{ds}_{seq}.npz"))
    spec_p = REPO / f"results/pdv2_matching_mining_20261014/mining/{ds}_{seq}_spec.npz"
    cache, spec = dict(np.load(cache_p)), dict(np.load(spec_p))
    assert np.array_equal(spec["scan_ids"], cache["scan_ids"])
    spec_z = (spec["sk_re"] + 1j * spec["sk_im"]).astype(np.complex64)[:, :, :8]

    t0 = time.time()
    out, _, timings = encode_sequence(ds, str(ROOT_OF[ds]), seq, reference_poses=True)
    rep = {"seq": a.seq, "ref_cache": str(cache_p.relative_to(REPO)),
           "ref_spec": str(spec_p.relative_to(REPO)), "timings_s": timings,
           "wall_s": time.time() - t0,
           "keyframes": keyframe_set(out["scan_ids"], cache["scan_ids"]),
           "poses_equal_poses_gt": bool(np.array_equal(out["poses"], out["poses_gt"]))}
    _, im, ir = np.intersect1d(out["scan_ids"], cache["scan_ids"], return_indices=True)
    rep["fields_on_common_keyframes"] = {
        "timestamps": compare(out["timestamps"][im], cache["timestamps"][ir]),
        "poses": compare(out["poses"][im], cache["poses"][ir]),
        "d": compare(out["d"][im], cache["descriptors"][ir]),
        "z": compare(out["z"][im], spec_z[ir]),
    }
    if ds == "kitti":
        path = ROOT_OF["kitti"] / "sequences" / seq / "calib.txt"
        (line,) = [l for l in path.read_text().splitlines() if l.startswith("Tr:")]
        ref = np.eye(4)
        ref[:3] = np.fromstring(line.split(":", 1)[1], sep=" ").reshape(3, 4)
        rep["lidar_to_pose"] = compare(out["lidar_to_pose"][None], ref[None])
    else:
        rep["lidar_to_pose_absent"] = "lidar_to_pose" not in out
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"train_{ds}_{seq}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
