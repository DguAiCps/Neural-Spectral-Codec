#!/usr/bin/env python3
"""Equivalence of nsd.model against the reference model on cached test inputs (not shipped).

    docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
        python3 release/cvpr2027_code/verify/verify_model.py [--sequences kitti/00 ...]

For each sequence: the reference graph (same function the reference evaluation uses) and the reference model
(u512 checkpoint) against nsd.model.build_graph from the cache arrays (d, z, poses) and the converted weights.
Compares graph tensors, attention of both layers, the strengths (reference) and z_refined. Also checks that the
untrained initialisation equals uniform subtraction bitwise.
"""
import argparse
import json

import numpy as np
import torch

import _reference as R
from nsd.model import NSDRefiner, build_graph, load_refiner, refine_spectra

DEFAULT = ["kitti/00", "kitti360/0000", "helipr/Town01", "mulran/DCC01", "nclt/2012-01-08", "mcd/kth_day_06"]


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.detach().cpu(), b.detach().cpu()
    return dict(shape=list(a.shape), bitwise=bool(torch.equal(a, b)), max_abs=float((a - b).abs().max()) if a.numel() else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=DEFAULT)
    ap.add_argument("--out")
    a = ap.parse_args()
    R.configure()
    report = dict(device=R.DEVICE, sequences={})
    nets = {s: (R.S.load(R.CFG, s, 512), load_refiner(R.RELEASE / f"assets/weights/s{s}.pth", R.DEVICE)) for s in (4, 5, 6)}
    for seq in a.sequences:
        graph, _, _ = R.P.prior.graph_inputs("test", seq)
        cache, *_rest, paths = R.P.inputs("test", seq)
        z = R.P.run.white.coefficients(paths[1])
        mine = build_graph(cache["descriptors"], z, cache["poses"], device=R.DEVICE)
        rec = dict(nodes=len(z), graph={
            "d": diff(mine["d"], graph.x), "edges": diff(mine["edges"], graph.edge_index),
            "geometry": diff(mine["geometry"], graph.edge_attr[:, :2]),
            "edge_attr_unused_cols_const": bool(torch.all(graph.edge_attr[:, 2:4] == 0) and torch.all(graph.edge_attr[:, 4] == 1)),
            "spectrum": diff(mine["spectrum"], graph.spectrum), "neighbour": diff(mine["neighbour"], graph.transport_indices),
            "mask": diff(mine["mask"], graph.transport_mask), "phase": diff(mine["phase"], graph.transport_phase)})
        with torch.no_grad():
            rec["uniform_subtraction"] = diff(refine_spectra(mine["spectrum"], mine["neighbour"], mine["mask"], mine["phase"]),
                                              R.P.prior.filtered(graph, -0.5))
            for seed, (ref, net) in nets.items():
                z_ref = ref(graph)
                z_new = net(mine)
                rec[f"s{seed}"] = dict(
                    z_refined=diff(z_new, z_ref),
                    attention=[diff(n.attention, r.attention) for n, r in zip(net.convs, ref.convs)],
                    reference_strengths_all_minus_half=bool(torch.all(ref.last_strengths == -0.5)))
        report["sequences"][seq] = rec
        print(seq, json.dumps({k: (v["z_refined"] if k.startswith("s") else v) for k, v in rec.items() if k != "graph"}), flush=True)
        print("  graph bitwise:", {k: v["bitwise"] if isinstance(v, dict) else v for k, v in rec["graph"].items()}, flush=True)
    # untrained initialisation = uniform subtraction (Sec. 3.2)
    from nsd.train import initial_model
    with torch.no_grad():
        for seed in (1, 4):
            net = initial_model(seed).to(R.DEVICE)
            report[f"init_seed{seed}_equals_uniform"] = diff(net(mine), refine_spectra(mine["spectrum"], mine["neighbour"], mine["mask"], mine["phase"]))
            ref = R.S.build(R.S.parse(R.CFG), seed, R.S.xstats())
            report[f"init_seed{seed}_params_vs_reference"] = compare_init(net, ref)
    print(json.dumps({k: v for k, v in report.items() if k != "sequences"}, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)


def compare_init(net: NSDRefiner, ref) -> dict:
    sys_path_convert = __import__("convert_weights")
    clean = sys_path_convert.convert(ref.state_dict())
    own = net.state_dict()
    return {k: bool(torch.equal(own[k].cpu(), v.cpu())) for k, v in clean.items()}


if __name__ == "__main__":
    main()
