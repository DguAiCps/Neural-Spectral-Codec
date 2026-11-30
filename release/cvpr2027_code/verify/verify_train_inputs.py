#!/usr/bin/env python3
"""Training inputs from shared-interface fields vs the reference training inputs (not shipped).

    docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
        python3 release/cvpr2027_code/verify/verify_train_inputs.py [--sequences kitti/05 helipr/Bridge01] [--out FILE]

Builds, from the cached per-keyframe arrays (d = descriptors, z = DFT coefficients 1..8, poses = reference poses of the
training cache, KITTI calib Tr), the graph with nsd.model.build_graph and the fixed pairs with nsd.train.build_pool,
and compares them with results/pdv2_diffattn_complex_learn_20261104/train_inputs/*.pt and
results/pdv2_scratch_pilot_20261116/step2/pools/train/*/pool.npz.
"""
import argparse
import json

import numpy as np
import torch

import _reference as R
from nsd.model import build_graph
from nsd.train import build_pool


def kitti_tr(seq: str) -> np.ndarray:
    path = "/workspace/data/kitti/dataset/sequences/%s/calib.txt" % seq.split("/")[1]
    tr = np.eye(4)
    line = [l for l in open(path).read().splitlines() if l.startswith("Tr:")][0]
    tr[:3] = np.array(line.split(":", 1)[1].split(), np.float64).reshape(3, 4)
    return tr


def eq(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    same = a.shape == b.shape and np.array_equal(a, b)
    return dict(bitwise=bool(same), max_abs=float(np.abs(a.astype(np.complex128) - b).max()) if a.shape == b.shape else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=["kitti/05", "helipr/Bridge01"])
    ap.add_argument("--out")
    a = ap.parse_args()
    assets = R.RELEASE / "assets"
    omega = np.load(assets / "remetric_weights.npy")
    fw = json.loads((assets / "matching.json").read_text())["fusion_weights"]
    weights = np.array([fw["key"], fw["aux"], fw["spectral_alignment"], fw["column_alignment"]], np.float32)
    report = {}
    for seq in a.sequences:
        name = seq.replace("/", "_")
        audit = json.loads((R.P.recal.OUT / "train_inputs" / (name + ".json")).read_text())["audit"]
        cache_path, spec_path = [R.REPO / p for p in audit["inputs"]]
        cache = np.load(cache_path)
        with np.load(spec_path) as s:
            assert np.array_equal(s["scan_ids"], cache["scan_ids"])
            z = s["sk_re"][:, :, :8].astype(np.float32) + 1j * s["sk_im"][:, :, :8].astype(np.float32)
        d, poses = cache["descriptors"], cache["poses"]
        tr = kitti_tr(seq) if seq.startswith("kitti/") else None
        mine = build_graph(d, z, poses, tr)
        ref = torch.load(R.P.recal.OUT / "train_inputs" / (name + ".pt"), map_location="cpu", weights_only=False)
        graph = {k: eq(mine[k].numpy(), getattr(ref, r).cpu().numpy()) for k, r in
                 (("d", "x"), ("edges", "edge_index"), ("spectrum", "spectrum"), ("neighbour", "transport_indices"),
                  ("mask", "transport_mask"), ("phase", "transport_phase"))}
        graph["geometry"] = eq(mine["geometry"].numpy(), ref.edge_attr[:, :2].cpu().numpy())
        pool = build_pool(d, z, poses, poses[:, :3, 3].astype(np.float64), omega, weights)
        refpool = R.P.run.ARR(R.P.NEWPOOLS / "train" / name / "pool.npz")
        pools = {k: eq(pool[k], refpool[k]) for k in refpool if k != "group"}
        report[seq] = dict(nodes=len(d), graph=graph, pool=pools, pairs=len(pool["query_idx"]))
        print(seq, len(d), {k: v["bitwise"] for k, v in graph.items()}, {k: (v["bitwise"], v["max_abs"]) for k, v in pools.items()}, flush=True)
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
