"""Scratch: time sub-steps of the measure_cost stages (not shipped)."""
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
from nsd.model import WINDOW, build_graph, load_refiner, odometry_yaw, refine  # noqa
import measure_cost as M  # noqa

deterministic()
assets = matching.load_assets(PKG / "assets")
net = load_refiner(PKG / "assets/weights/s4.pth", "cpu")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
n_map = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
first = n_map + index.MIN_GAP - 1 + matching.LAG
last = first + 96
state = M.OnlineNSD(net, assets, last, "cpu")
state.fill(d[:first], z[:first], poses[:first])


def bench(name, fn, reps=300):
    for _ in range(20):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms  (median {1e3*np.median(ts):.4f})")


t = first
state.update(d[t], z[t], poses[t])
q = t - matching.LAG
ids = index.candidates(state.r, state.m, q)
rows = np.r_[ids, q]
print("ids", len(ids))

bench("update total", lambda: (setattr(state, "n", t), state.update(d[t], z[t], poses[t])))
bench("query total", lambda: state.query(q))

# query parts
n_prefix = q - index.MIN_GAP + 1
bench("  r matvec", lambda: state.r[:n_prefix] @ state.r[q])
bench("  m matvec", lambda: state.m[:n_prefix] @ state.m[q])
bench("  prefix_topk r", lambda: index.prefix_topk(state.r, q, n_prefix, 100))
bench("  prefix_topk m", lambda: index.prefix_topk(state.m, q, n_prefix, 100))
bench("  candidates", lambda: index.candidates(state.r, state.m, q))
zr = state.z_refined[rows]
bench("  alignment_bank", lambda: matching.alignment_bank(state.z_refined[rows]))
bank = matching.alignment_bank(zr)
loc = np.arange(len(ids))
bench("  spectral_alignment", lambda: matching.spectral_alignment(bank, len(ids), loc))
bench("  column_alignment", lambda: matching.column_alignment(bank, len(ids), loc))
bench("  returned_place", lambda: matching.returned_place(state.r[rows], state.m[rows], bank, len(ids), loc,
                                                           assets["fusion_weights"]))
j = int(ids[matching.returned_place(state.r[rows], state.m[rows], bank, len(ids), loc, assets["fusion_weights"])])
bench("  temporal_plan", lambda: matching.temporal_plan(state.travel[:state.n], [q], [j]))
plan = matching.temporal_plan(state.travel[:state.n], [q], [j])
frames, local = np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True)
local = local.reshape(2, *plan["query"].shape)
print("frames", len(frames))
with torch.no_grad():
    zt = torch.from_numpy(state.z_refined[frames])
    bench("  acceptance_banks", lambda: matching.acceptance_banks(torch.from_numpy(state.z_refined[frames]),
                                                                  assets["whitening_matrix"]))
    banks = matching.acceptance_banks(zt, assets["whitening_matrix"])
    chunk = {"query": torch.from_numpy(local[0]), "candidate": torch.from_numpy(local[1]),
             "weight": torch.from_numpy(plan["weight"])}
    bench("  temporal_score", lambda: matching.temporal_score(banks, chunk, assets["whitened_mix"],
                                                              assets["score_calibration"]))

# update parts
window = state.poses[state.n - M.RAW:state.n]
bench("  build_graph", lambda: build_graph(state.d_raw, state.z_raw, window))
graph = build_graph(state.d_raw, state.z_raw, window)
with torch.no_grad():
    bench("  net(graph) no_grad", lambda: net(graph))
    bench("  net.attention", lambda: net.attention(graph))
    att = net.attention(graph)
    from nsd.model import refine_spectra
    bench("  refine_spectra", lambda: refine_spectra(graph["spectrum"], graph["neighbour"], graph["mask"],
                                                     graph["phase"], att))
with torch.inference_mode():
    bench("  net(graph) inference_mode", lambda: net(graph))
bench("  odometry_yaw", lambda: odometry_yaw(np.concatenate((state.poses[:1], window)))[1:])
bench("  remetric+aux", lambda: (index.remetric_key(d[t][None], assets["remetric_weights"]),
                                 index.aux_magnitude_index(z[t][None])))
