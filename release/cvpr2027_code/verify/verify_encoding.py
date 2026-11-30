#!/usr/bin/env python3
"""Equivalence check of the clean encoder (nsd.data/odometry/keyframes/encoding) against the
reference research caches. Not shipped. Run inside the GPU container from the repo root:

    python3 release/cvpr2027_code/verify/verify_encoding.py --seq kitti/07 --mode cached
    python3 release/cvpr2027_code/verify/verify_encoding.py --seq kitti/07 --mode kiss

--mode cached  reuse the reference per-scan KISS-ICP poses (results/pdv2_c3/odometry)
--mode kiss    rerun KISS-ICP with nsd.odometry and compare poses and keyframes as well
--ref-check N  also re-run the reference encoder (CPU) on the first N keyframes to measure the
               noise floor of the cached descriptors (reference vs cache, clean vs reference)

Compared against
  keyframes + d     data/preprocessed_v2_odom/cache_*_<ds>_test_<seq>.npz  (NCLT: data/nclt_fov/odom)
  z                 data/preprocessed_v2_odom_bevclip/testspec_<ds>_<seq>.npz  (sk_re/sk_im[:, :, :8])
  per-scan poses    results/pdv2_c3/odometry/<ds>_<seq>.npz
Writes release/cvpr2027_code/verify/_out/<mode>_<ds>_<seq>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "tools"))

from encode_sequence import encode_sequence  # noqa: E402
from nsd.data import open_sequence  # noqa: E402
from nsd.encoding import encode_scan  # noqa: E402
from nsd.keyframes import select_keyframes  # noqa: E402

DATA = Path("/workspace/data")
ROOT_OF = {"kitti": DATA / "kitti/dataset", "kitti360": DATA / "kitti360", "nclt": DATA / "nclt",
           "helipr": DATA / "helipr", "mulran": DATA / "mulran", "mcd": DATA / "mcd_extracted"}
OUT = PKG / "verify/_out"


def ref_paths(ds, seq):
    if ds == "nclt":
        (cache,) = sorted((REPO / "data/nclt_fov/odom").glob(f"cache_*_nclt_test_{seq}.npz"))
    else:
        (cache,) = sorted((REPO / "data/preprocessed_v2_odom").glob(f"cache_*_{ds}_test_{seq}.npz"))
    return (cache, REPO / f"data/preprocessed_v2_odom_bevclip/testspec_{ds}_{seq}.npz",
            REPO / f"results/pdv2_c3/odometry/{ds}_{seq}.npz")


def compare(a, b):
    """max abs diff, max abs diff relative to max |b|, element exact-match rate, row exact rate."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    diff = np.abs(a.astype(np.complex128 if np.iscomplexobj(a) else np.float64) - b)
    eq = (a == b)
    rel = diff / np.maximum(np.abs(b), 1e-30)
    worst = np.unravel_index(int(rel.argmax()), rel.shape) if diff.size else None
    return {"worst_rel_at": [int(i) for i in worst] if worst else None,
            "worst_rel_values": [str(a[worst]), str(b[worst])] if worst else None,
            "shape": list(a.shape), "max_abs": float(diff.max()) if diff.size else 0.0,
            "max_rel_to_scale": float(diff.max() / max(np.abs(b).max(), 1e-30)) if diff.size else 0.0,
            "max_rel_elem": float(rel.max()) if diff.size else 0.0,
            "exact_rate": float(eq.mean()) if eq.size else 1.0,
            "exact_rows": float(eq.reshape(len(a), -1).all(1).mean()) if eq.size else 1.0}


def keyframe_set(mine, ref):
    mine, ref = np.asarray(mine), np.asarray(ref)
    common = np.intersect1d(mine, ref)
    first = next((k for k in range(min(len(mine), len(ref))) if mine[k] != ref[k]), None)
    return {"n_mine": int(len(mine)), "n_ref": int(len(ref)),
            "identical": bool(len(mine) == len(ref) and (mine == ref).all()),
            "n_common": int(len(common)), "jaccard": float(len(common) / len(np.union1d(mine, ref))),
            "first_divergence_index": first}


def reference_check(ds, seq, scan_ids, cache_d, spec_z, n):
    """Re-run the reference encoders (CPU) on the first n keyframes."""
    for p in (REPO, REPO / "src", REPO / "scripts"):
        sys.path.insert(0, str(p))
    from _pd_build_test_caches import _effective_config, _make_desc_encoder, _make_loader
    from _bevclip_spec import BP, _sketch
    cfg = _effective_config()
    if ds == "nclt":
        from _nclt_fov_fix import fixed_config
        cfg = fixed_config()
    import torch
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    encs = {dev: _make_desc_encoder(cfg, ds, dev) for dev in devices}
    loader = _make_loader(ds, seq)
    clean = open_sequence(ds, str(ROOT_OF[ds]), seq)
    ref_d = {dev: [] for dev in devices}
    ref_z, my_d, my_z, pts_equal = [], [], [], 0
    for sid in scan_ids[:n]:
        p_ref = loader[int(sid)]["points"]
        p_me = clean.points(int(sid))
        pts_equal += int(np.array_equal(p_ref[:, :3], p_me))
        for dev, enc in encs.items():
            ref_d[dev].append(enc.encode_points(p_ref).detach().cpu().numpy())
        bev, _ = BP.project(p_ref, keep_intensity=False)
        ref_z.append(_sketch(np.maximum(bev, 0.0))[:, :8])
        d, z = encode_scan(p_me, ds)
        my_d.append(d)
        my_z.append(z)
    ref_z, my_d, my_z = map(np.stack, (ref_z, my_d, my_z))
    ref_d = {dev: np.stack(v) for dev, v in ref_d.items()}
    rep = {"n": int(n), "points_identical_rate": pts_equal / n}
    for dev, v in ref_d.items():
        rep[f"d_ref{dev}_vs_cache"] = compare(v, cache_d[:n])
        rep[f"d_clean_vs_ref{dev}"] = compare(my_d, v)
    return {**rep,
            "z_refcpu_vs_cache": compare(ref_z, spec_z[:n]),
            "z_clean_vs_refcpu": compare(my_z, ref_z)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="dataset/sequence, e.g. kitti/07")
    ap.add_argument("--mode", choices=("cached", "kiss"), default="cached")
    ap.add_argument("--ref-check", type=int, default=0)
    a = ap.parse_args()
    ds, seq = a.seq.split("/", 1)
    cache_p, spec_p, odom_p = ref_paths(ds, seq)
    cache, spec, odom = dict(np.load(cache_p)), dict(np.load(spec_p)), np.load(odom_p)
    spec_z = (spec["sk_re"] + 1j * spec["sk_im"]).astype(np.complex64)[:, :, :8]
    assert np.array_equal(spec["scan_ids"], cache["scan_ids"])
    rep = {"seq": a.seq, "mode": a.mode, "ref_cache": str(cache_p.relative_to(REPO)),
           "ref_spec": str(spec_p.relative_to(REPO))}

    t0 = time.time()
    poses_in = odom["odom_poses"] if a.mode == "cached" else None
    out, scan_poses, timings = encode_sequence(ds, str(ROOT_OF[ds]), seq, poses_in)
    rep["timings_s"] = timings
    rep["wall_s"] = time.time() - t0

    # Reader: every scan, against the per-scan arrays stored next to the reference odometry.
    clean = open_sequence(ds, str(ROOT_OF[ds]), seq)
    rep["reader"] = {"n_scans": len(clean), "n_scans_ref": int(len(odom["gt_poses"])),
                     "timestamps": compare(clean.timestamps, odom["timestamps"]),
                     "poses_gt": compare(clean.poses_gt, odom["gt_poses"])}

    # Keyframes on the cached reference odometry poses (always) and on our own run (kiss mode).
    kf_cached = select_keyframes(odom["odom_poses"], clean.timestamps)
    rep["keyframes_on_cached_poses"] = keyframe_set(kf_cached, cache["scan_ids"])
    rep["keyframes_output"] = keyframe_set(out["scan_ids"], cache["scan_ids"])
    if a.mode == "kiss":
        rep["odometry_poses_vs_ref"] = compare(scan_poses, odom["odom_poses"])
        rep["odometry_translation_max_m"] = float(
            np.abs(scan_poses[:, :3, 3] - odom["odom_poses"][:, :3, 3]).max())

    # Per-keyframe fields on the keyframes both sides share.
    _, im, ir = np.intersect1d(out["scan_ids"], cache["scan_ids"], return_indices=True)
    rep["fields_on_common_keyframes"] = {
        "timestamps": compare(out["timestamps"][im], cache["timestamps"][ir]),
        "poses": compare(out["poses"][im], cache["poses"][ir]),
        "poses_gt": compare(out["poses_gt"][im], cache["poses_gt"][ir]),
        "d": compare(out["d"][im], cache["descriptors"][ir]),
        "z": compare(out["z"][im], spec_z[ir]),
    }
    if a.ref_check:
        rep["reference_cpu_check"] = reference_check(
            ds, seq, cache["scan_ids"], cache["descriptors"], spec_z, a.ref_check)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.mode}_{ds}_{seq}.json"
    path.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()
