"""Scratch: torch.profiler on acceptance_score and the window refine (not shipped)."""
import os, sys
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd import deterministic, index, matching  # noqa
from nsd.model import build_graph, load_refiner, odometry_yaw  # noqa
import measure_cost as M  # noqa
deterministic()
assets = matching.load_assets(PKG / "assets")
net = load_refiner(PKG / "assets/weights/s4.pth", "cpu")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy")
travel = matching.arc_length(poses)
whitening = torch.as_tensor(assets["whitening_matrix"]).to("cpu", torch.complex64)
q, j = 10074, 3000
plan = matching.temporal_plan(travel[:q + 16], [q], [j])
frames, local = np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True)
loc = torch.from_numpy(local.reshape(2, *plan["query"].shape))
zt = torch.from_numpy(z_ref[frames]); w = torch.from_numpy(plan["weight"])
sl = slice(10000, 10021)
g = build_graph(d[sl], z[sl], poses[sl])
which = sys.argv[1]
with torch.no_grad():
    if which == "score":
        fn = lambda: M.acceptance_score(zt, loc[0], loc[1], w, whitening, 0.25, assets["score_calibration"])
    else:
        fn = lambda: M.refine_spectra(g["spectrum"], g["neighbour"], g["mask"], g["phase"], net.attention(g))
    for _ in range(50): fn()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(200): fn()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
