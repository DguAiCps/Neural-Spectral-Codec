"""Scratch: query-stage variants, timing and equality against nsd.matching (not shipped)."""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch
from torch.nn import functional as F

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "tools"))
from nsd import deterministic, index, matching  # noqa
from nsd.model import load_refiner  # noqa
import measure_cost as M  # noqa

deterministic()
assets = matching.load_assets(PKG / "assets")
net = load_refiner(PKG / "assets/weights/s4.pth", "cpu")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z, poses = s["d"], s["z"], s["poses"]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy") if (PKG / "verify/_cost/scratch/z_refined_full.npy").exists() else None
if z_ref is None:
    from nsd.model import refine
    z_ref = refine(net, d, z, poses)
    np.save(PKG / "verify/_cost/scratch/z_refined_full.npy", z_ref)
r = index.remetric_key(d, assets["remetric_weights"])
m = index.aux_magnitude_index(z)
travel = matching.arc_length(poses)
W = assets["fusion_weights"]


def bench(name, fn, reps=300):
    for _ in range(20):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms  (median {1e3*np.median(ts):.4f})")


def cues_linear(bank, k):
    spectrum, norm, (columns, mask) = bank
    spectral = np.fft.irfft((spectrum[:k] * np.conj(spectrum[k])).sum(1), n=60, axis=-1).max(-1) / (norm[:k] * norm[k])
    corr = np.fft.irfft((columns[:k] * np.conj(columns[k])).sum(1), n=60, axis=-1)
    count = np.fft.irfft(mask[:k] * np.conj(mask[k]), n=60, axis=-1)
    column = np.where(count > 0.5, corr / np.maximum(count, 1.0), -1.0).max(-1)
    return spectral, column


def cues_linear8(z_rows, bank, k):
    _, norm, (columns, mask) = bank
    product = np.zeros((k, 31), np.complex64)
    product[:, 1:9] = (z_rows[:k] * np.conj(z_rows[k])).sum(1)
    spectral = np.fft.irfft(product, n=60, axis=-1).max(-1) / (norm[:k] * norm[k])
    corr = np.fft.irfft((columns[:k] * np.conj(columns[k])).sum(1), n=60, axis=-1)
    count = np.fft.irfft(mask[:k] * np.conj(mask[k]), n=60, axis=-1)
    column = np.where(count > 0.5, corr / np.maximum(count, 1.0), -1.0).max(-1)
    return spectral, column


def winner_linear(q, ids):
    rows = np.r_[ids, q]
    zr = z_ref[rows]
    bank = matching.alignment_bank(zr)
    k = len(ids)
    spectral, column = cues_linear8(zr, bank, k)
    fixed = (W[0] * matching.minmax(r[ids] @ r[q]) + W[1] * matching.minmax(m[ids] @ m[q])).astype(np.float32)
    fused = fixed + W[2] * matching.minmax(spectral) + W[3] * matching.minmax(column)
    return int(ids[np.argmax(fused)])


def winner_pkg(q, ids):
    rows = np.r_[ids, q]
    bank = matching.alignment_bank(z_ref[rows])
    return int(ids[matching.returned_place(r[rows], m[rows], bank, len(ids), np.arange(len(ids)), W)])


q = 10044 + 30
ids = index.candidates(r, m, q)
rows = np.r_[ids, q]
k = len(ids)
zr = z_ref[rows]
bank = matching.alignment_bank(zr)
loc = np.arange(k)
s0 = matching.spectral_alignment(bank, k, loc)
c0 = matching.column_alignment(bank, k, loc)
s1, c1 = cues_linear(bank, k)
s2, c2 = cues_linear8(zr, bank, k)
print("dtypes", s0.dtype, c0.dtype, s1.dtype, c1.dtype, s2.dtype, c2.dtype)
print("spectral diff", np.abs(s1 - s0).max(), np.abs(s2 - s0).max(), "column diff", np.abs(c1 - c0).max(), np.abs(c2 - c0).max())
bench("alignment_bank", lambda: matching.alignment_bank(z_ref[rows]))
bench("spectral+column pkg", lambda: (matching.spectral_alignment(bank, k, loc), matching.column_alignment(bank, k, loc)))
bench("cues_linear", lambda: cues_linear(bank, k))
bench("cues_linear8", lambda: cues_linear8(zr, bank, k))
bench("winner pkg", lambda: winner_pkg(q, ids))
bench("winner linear", lambda: winner_linear(q, ids))

if "--flips" in sys.argv:
    t0 = time.time()
    flips = 0
    qs = np.arange(index.MIN_GAP, len(d) - matching.LAG)
    for qq in qs:
        cand = index.candidates(r, m, int(qq))
        if winner_pkg(int(qq), cand) != winner_linear(int(qq), cand):
            flips += 1
            print("flip at", qq)
    print("queries", len(qs), "flips", flips, time.time() - t0)
