#!/usr/bin/env python3
"""Check nsd.index + nsd.matching against the reference matching pipeline (not shipped).

For each sequence: reference inputs (d, z, odometry poses) and the reference model's z' (seed 4, 512 updates)
are fed to nsd.matching.match_sequence. Compared:
  * candidate union vs the stored reference candidate pool,
  * returned place / score vs the stored test ledger (produced on GPU),
  * returned place / score vs the reference pipeline re-run on the same device (CPU here),
  * evaluation columns (min past distance, returned distance) from nsd.metrics vs the stored ledger.

docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
    python3 release/cvpr2027_code/verify/verify_matching.py [--device cpu] [--seed 4] [sequences ...]
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
DEFAULT = ["kitti/08", "helipr/Town01", "mulran/DCC01", "nclt/2012-01-08", "mcd/kth_day_06", "mcd/tuhh_night_07"]
CFG = "x=log__n=ln__g=frozen__lr=1e-3__U=1536"


def cpu_only() -> None:
    """Let the GPU-written reference code run on CPU (comparison script only)."""
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, "map_location": "cpu"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="*", default=DEFAULT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()
    if args.device == "cpu":
        cpu_only()
    torch.set_num_threads(1)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(PKG)]
    import _pdv2_scratch_search_20261116 as S
    from nsd import index, matching, metrics
    P = S.P
    run, prior, pipeline = P.run, P.prior, P.pipeline
    P.run.white.prior.BASE.exp.old.base.inputs.__globals__["frozen_guard"] = lambda *a, **k: {}
    P.e.configure()
    assets = matching.load_assets(PKG / "assets")
    net = S.load(CFG, args.seed, 512)
    tag = f"{CFG}@s{args.seed}@u512"
    report = {}
    out = PKG / "verify" / f"verify_matching_s{args.seed}_{args.device}.json"
    for seq in args.sequences:
        tick = time.time()
        name = seq.replace("/", "_")
        cache, pos, minimum, travel, bank, _, _, paths = P.inputs("test", seq)
        graph, _, _ = prior.graph_inputs("test", seq)
        with torch.no_grad():
            z_ref = net(graph)
        z = run.white.coefficients(paths[1])
        z_refined = z_ref.cpu().numpy()
        mine = matching.match_sequence(cache["descriptors"], z, z_refined, cache["poses"], assets, args.device)
        q, j, v = mine["query"], mine["returned"], mine["score"]
        stored = np.load(REPO / "results/pdv2_scratch_search_20261116/ledgers/test" / name / (tag + ".npz"))
        rec = dict(queries=len(q), query_equal=bool(np.array_equal(q, stored["query_idx"])))

        # candidate union, keys
        r = index.remetric_key(cache["descriptors"], assets["remetric_weights"])
        m = index.aux_magnitude_index(z)
        rec["key_bitwise_equal"] = bool(np.array_equal(r, pipeline.raw_key(cache["descriptors"])))
        rec["aux_bitwise_equal"] = bool(np.array_equal(m, bank[0]))
        pool = np.load(REPO / "results/pdv2_diffattn_contrast_test_20261104/test" / name / "candidate_pool.npz")
        same = [np.array_equal(index.candidates(r, m, int(t)), pool["ids"][pool["offset"][n]:pool["offset"][n + 1]])
                for n, t in enumerate(pool["query"])]
        rec["candidate_union_equal_rate"] = float(np.mean(same))

        # vs stored GPU ledger
        rec["vs_stored"] = dict(returned_equal_rate=float(np.mean(j == stored["j_star"])),
                                score_bitwise_equal_rate=float(np.mean(v == stored["score"])),
                                score_max_abs_diff=float(np.abs(v - stored["score"]).max()))
        same_j = j == stored["j_star"]
        rec["vs_stored"]["score_max_abs_diff_same_returned"] = float(np.abs(v - stored["score"])[same_j].max())

        # vs reference pipeline on the same device
        base_pool = run.ARR(P.TEST / "test" / name / "candidate_pool.npz")
        new_w, lam = P.selected()
        raw = pipeline.raw_key(cache["descriptors"])
        static = [new_w[0] * run.base.minmax(raw[ids] @ raw[t]) + new_w[1] * run.base.minmax(bank[0][ids] @ bank[0][t])
                  for t, ids in ((t, base_pool["ids"][base_pool["offset"][n]:base_pool["offset"][n + 1]])
                                 for n, t in enumerate(base_pool["query"]))]
        ref_pool = dict(base_pool, static=np.concatenate(static).astype(np.float32))
        j_ref = pipeline.winners(ref_pool, run.base.variant_inputs(z_refined, 8), new_w)
        plan = prior.base.prior.plan(travel, base_pool["query"], j_ref)
        with torch.no_grad():
            v_ref = np.concatenate([P.score(z_ref, {k: torch.from_numpy(x[s:s + 128]).to(z_ref.device) for k, x in plan.items()}, lam).cpu().numpy()
                                    for s in range(0, len(j_ref), 128)]).astype(np.float64)
        mplan = matching.temporal_plan(matching.arc_length(cache["poses"]), q, j)
        rec["vs_reference_same_device"] = dict(
            returned_equal_rate=float(np.mean(j == j_ref)), score_bitwise_equal_rate=float(np.mean(v == v_ref)),
            score_max_abs_diff=float(np.abs(v - v_ref).max()),
            plan_equal=all(np.array_equal(mplan[k], plan[k]) for k in plan) if np.array_equal(j, j_ref) else None)
        rec["reference_cpu_vs_stored"] = dict(returned_equal_rate=float(np.mean(j_ref == stored["j_star"])),
                                              score_max_abs_diff=float(np.abs(v_ref - stored["score"]).max()))

        # evaluation columns
        gt = cache["poses_gt"][:, :3, 3]
        rec["min_past_equal"] = bool(np.array_equal(metrics.min_past_distance(gt, q), stored["min_past_gt_dist"]))
        rec["top1_dist_equal_where_returned_equal"] = bool(np.array_equal(
            metrics.returned_distance(gt, q, j)[same_j], stored["top1_geo_dist"][same_j]))
        mm = metrics.sequence_metrics(metrics.min_past_distance(gt, q), metrics.returned_distance(gt, q, j), v)
        ms = metrics.sequence_metrics(stored["min_past_gt_dist"], stored["top1_geo_dist"], stored["score"])
        rec["metrics_mine"] = mm
        rec["metrics_stored"] = ms
        rec["seconds"] = round(time.time() - tick, 1)
        report[seq] = rec
        print(seq, json.dumps(rec), flush=True)
        out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
