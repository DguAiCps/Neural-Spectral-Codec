"""Scratch: query sub-steps with the current tool (not shipped)."""
import os, sys, time
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd import deterministic, index, matching  # noqa
import measure_cost as M  # noqa
deterministic()
assets = matching.load_assets(PKG / "assets")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy")
r = index.remetric_key(d, assets["remetric_weights"]); m = index.aux_magnitude_index(z)
travel = matching.arc_length(poses)
whitening = torch.as_tensor(assets["whitening_matrix"]).to("cpu", torch.complex64)
def bench(name, fn, reps=500):
    for _ in range(20): fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms  (median {1e3*np.median(ts):.4f})")
q = 10074
ids = index.candidates(r, m, q)
rows = np.r_[ids, q]
j = int(ids[matching.returned_place(r[rows], m[rows], matching.alignment_bank(z_ref[rows]), len(ids), np.arange(len(ids)), assets["fusion_weights"])])
n = q + 16
plan = matching.temporal_plan(travel[:n], [q], [j])
frames, local = np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True)
loc = torch.from_numpy(local.reshape(2, *plan["query"].shape))
zt = torch.from_numpy(z_ref[frames]); w = torch.from_numpy(plan["weight"])
with torch.no_grad():
    bench("acceptance_score (tool)", lambda: M.acceptance_score(zt, loc[0], loc[1], w, whitening, 0.25, assets["score_calibration"]))
    def orig():
        banks = matching.acceptance_banks(zt, assets["whitening_matrix"])
        return matching.temporal_score(banks, {"query": loc[0], "candidate": loc[1], "weight": w}, 0.25, assets["score_calibration"])
    bench("acceptance_banks+temporal_score", orig)
    bench("einsum", lambda: torch.einsum("kij,njk->nik", whitening, zt))
    bench("compress", lambda: matching.compress(zt))
    banks = torch.stack((matching.compress(zt), matching.compress(zt)))
    import torch.nn.functional as F
    sp = F.pad(banks, (1, 22))
    bench("irfft bank", lambda: torch.fft.irfft(sp, n=60, dim=-1))
    g = torch.fft.irfft(sp, n=60, dim=-1)
    bench("rfft bank", lambda: torch.fft.rfft(g, dim=-1))
    bench("norm dim2", lambda: g.norm(dim=2, keepdim=True))
    bench("torch.zeros small", lambda: torch.zeros(3))
    bench("add small", lambda: zt + zt)
bench("temporal_plan", lambda: matching.temporal_plan(travel[:n], [q], [j]))
bench("unique frames", lambda: np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True))
bench("candidates", lambda: index.candidates(r, m, q))
bench("alignment_bank", lambda: matching.alignment_bank(z_ref[rows]))
bank = matching.alignment_bank(z_ref[rows])
bench("returned_place", lambda: matching.returned_place(r[rows], m[rows], bank, len(ids), np.arange(len(ids)), assets["fusion_weights"]))
