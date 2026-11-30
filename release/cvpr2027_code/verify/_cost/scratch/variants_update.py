"""Scratch: state-update variants, bitwise equality with nsd.model and timing (not shipped)."""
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
from nsd import deterministic  # noqa
from nsd.model import (ETA, SLOTS, WINDOW, build_graph, edge_geometry, load_refiner, odometry_yaw,  # noqa
                       refine_spectra, temporal_edges)

deterministic()
net = load_refiner(PKG / "assets/weights/s4.pth", "cpu")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
RAW = 21
USED = [s for s in range(SLOTS) if s != WINDOW]


def transport_loop(spectrum, neighbour, mask, phase, attention):
    n = len(spectrum)
    norm = spectrum.abs().flatten(1).norm(dim=1).clamp_min(1e-12)
    y = spectrum / norm[:, None, None]
    y = y * phase.conj()[:, None]
    eta = torch.full((2, n, 1), ETA, device=spectrum.device)
    for step in range(2):
        a = attention[step].repeat_interleave(2, dim=-1) * mask[..., None]
        terms = a[:, :, None] * (y[neighbour] - y[:, None])
        update = torch.zeros_like(y)
        for slot in USED:
            update = update + terms[:, slot]
        y = y + eta[step, :, :, None] * update
    return y * phase[:, None]


def transport_sum(spectrum, neighbour, mask, phase, attention):
    n = len(spectrum)
    norm = spectrum.abs().flatten(1).norm(dim=1).clamp_min(1e-12)
    y = spectrum / norm[:, None, None]
    y = y * phase.conj()[:, None]
    eta = torch.full((2, n, 1), ETA, device=spectrum.device)
    for step in range(2):
        a = attention[step].repeat_interleave(2, dim=-1) * mask[..., None]
        update = (a[:, :, None] * (y[neighbour] - y[:, None])).sum(1)
        y = y + eta[step, :, :, None] * update
    return y * phase[:, None]


rng = np.random.default_rng(0)
starts = rng.choice(len(d) - RAW, 2000, replace=False)
bad_loop = bad_sum = 0
maxdiff_sum = 0.0
with torch.no_grad():
    for s0 in starts:
        sl = slice(s0, s0 + RAW)
        g = build_graph(d[sl], z[sl], poses[sl])
        yaw = odometry_yaw(np.concatenate((poses[:1], poses[sl])))[1:]
        g["phase"] = torch.from_numpy(np.exp(1j * yaw[:, None] * np.arange(1, 9)[None]).astype(np.complex64))
        att = net.attention(g)
        ref = refine_spectra(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att)
        a = transport_loop(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att)
        b = transport_sum(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att)
        bad_loop += not torch.equal(a, ref)
        bad_sum += not torch.equal(b, ref)
        maxdiff_sum = max(maxdiff_sum, float((b - ref).abs().max()))
print("windows", len(starts), "loop mismatches", bad_loop, "sum mismatches", bad_sum, "sum maxdiff", maxdiff_sum)


def bench(name, fn, reps=500):
    for _ in range(20):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms  (median {1e3*np.median(ts):.4f})")


with torch.no_grad():
    bench("refine_spectra", lambda: refine_spectra(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att))
    bench("transport_loop", lambda: transport_loop(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att))
    bench("transport_sum", lambda: transport_sum(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att))
    bench("attention", lambda: net.attention(g))
    edges = temporal_edges(RAW)
    bench("edge_geometry", lambda: edge_geometry(poses[sl], edges))
    bench("build_graph", lambda: build_graph(d[sl], z[sl], poses[sl]))
with torch.inference_mode():
    bench("attention inference_mode", lambda: net.attention(g))
    bench("transport_loop inference_mode", lambda: transport_loop(g["spectrum"], g["neighbour"], g["mask"], g["phase"], att))
