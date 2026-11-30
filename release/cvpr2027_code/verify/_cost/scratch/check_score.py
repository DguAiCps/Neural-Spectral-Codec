"""Scratch: tools/measure_cost.acceptance_score against nsd.matching.match_sequence on every query (not shipped)."""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "tools"))
from nsd import deterministic, index, matching  # noqa
import measure_cost as M  # noqa

deterministic()
assets = matching.load_assets(PKG / "assets")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy")
cache = PKG / "verify/_cost/scratch/match_full.npz"
if cache.exists():
    ref = dict(np.load(cache))
else:
    t0 = time.time()
    ref = matching.match_sequence(d, z, z_ref, poses, assets, "cpu")
    np.savez(cache, **ref)
    print("match_sequence", time.time() - t0)
travel = matching.arc_length(poses)
whitening = torch.as_tensor(assets["whitening_matrix"]).to("cpu", torch.complex64)
bad, worst = 0, 0.0
t0 = time.time()
with torch.no_grad():
    for k, (q, j) in enumerate(zip(ref["query"], ref["returned"])):
        # online semantics: only travel up to t = q + 15 is known
        n = int(q) + matching.LAG + 1
        plan = matching.temporal_plan(travel[:n], [int(q)], [int(j)])
        frames, local = np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True)
        local = torch.from_numpy(local.reshape(2, *plan["query"].shape))
        s = M.acceptance_score(torch.from_numpy(z_ref[frames]), local[0], local[1], torch.from_numpy(plan["weight"]),
                               whitening, assets["whitened_mix"], assets["score_calibration"])
        diff = abs(float(s[0]) - float(ref["score"][k]))
        bad += diff != 0.0
        worst = max(worst, diff)
print("queries", len(ref["query"]), "score mismatches", bad, "max diff", worst, "time", time.time() - t0)
