"""Scratch: line timing of tools/measure_cost.encode (not shipped)."""
import os, sys, time
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd import encoding as E  # noqa
from nsd.data import open_sequence  # noqa
import measure_cost as M  # noqa
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    scan_ids = s["scan_ids"]
seq = open_sequence("mulran", "/workspace/data/mulran", "Sejong01")
scans = [seq.points(int(scan_ids[t])) for t in range(10044, 10044 + 96)]
T = {}
def tick(name, t0):
    t = time.perf_counter(); T[name] = T.get(name, 0) + t - t0; return t
def enc(points, dataset="mulran"):
    t = time.perf_counter()
    x, y, z = E._finite_xyz(points); t = tick("finite", t)
    horizontal_sq = x ** 2 + y ** 2
    horizontal = np.sqrt(horizontal_sq); t = tick("hsq+sqrt", t)
    azimuth = E._azimuth(x, y); t = tick("azimuth", t)
    rng = np.sqrt(horizontal_sq + z ** 2)
    keep = (rng >= E.MIN_RANGE_M) & (rng <= E.MAX_RANGE_M) & np.isfinite(rng); t = tick("rng+keep", t)
    elevation = np.arctan2(z[keep], horizontal[keep]); t = tick("elevation", t)
    low, high = np.deg2rad(E.ELEVATION_RANGE_DEG[dataset][0]), np.deg2rad(E.ELEVATION_RANGE_DEG[dataset][1])
    row = np.clip(np.floor((elevation - low) / (high - low) * E.N_ROWS).astype(int), 0, E.N_ROWS - 1); t = tick("row", t)
    col = np.clip(np.floor(azimuth[keep] / (2 * np.pi) * E.N_AZIMUTH).astype(int), 0, E.N_AZIMUTH - 1); t = tick("col", t)
    image = np.full(E.N_ROWS * E.N_AZIMUTH, np.inf, dtype=np.float32)
    np.minimum.at(image, row * E.N_AZIMUTH + col, rng[keep]); t = tick("minimum.at", t)
    image[image == np.inf] = 0.0
    image = E.fill_empty_cells(image.reshape(E.N_ROWS, E.N_AZIMUTH)); t = tick("fill", t)
    d = E.octave_band_statistics(E.row_dft_magnitudes(image)); t = tick("stats", t)
    keep = (horizontal >= E.BEV_MIN_RANGE_M) & (horizontal < E.BEV_MAX_RANGE_M) & (z > E.BEV_MIN_HEIGHT_M); t = tick("bev keep", t)
    n_rings = int(E.BEV_MAX_RANGE_M - E.BEV_MIN_RANGE_M)
    ring = np.clip(np.floor(horizontal[keep] - E.BEV_MIN_RANGE_M).astype(int), 0, n_rings - 1); t = tick("ring", t)
    sector = np.clip(np.floor(azimuth[keep] / (2 * np.pi) * E.BEV_SECTORS).astype(int), 0, E.BEV_SECTORS - 1); t = tick("sector", t)
    bev = np.zeros(n_rings * E.BEV_SECTORS, dtype=np.float32)
    np.maximum.at(bev, ring * E.BEV_SECTORS + sector, z[keep].astype(np.float32)); t = tick("maximum.at", t)
    features = E.low_frequency_coefficients(E.average_rings(bev.reshape(n_rings, E.BEV_SECTORS))); t = tick("bev rest", t)
    return d, features
for p in scans[:10]: enc(p)
T.clear()
n = 0
t0 = time.perf_counter()
for _ in range(5):
    for p in scans:
        enc(p); n += 1
total = time.perf_counter() - t0
for k, v in T.items():
    print(f"{k:12s} {1e3 * v / n:.4f} ms")
print("total", 1e3 * total / n)
p = scans[0]
x, y, z = E._finite_xyz(p)
r2 = x**2 + y**2
print("finite frac", len(x) / len(p), "range keep frac", ((np.sqrt(r2 + z**2) >= 1) & (np.sqrt(r2 + z**2) <= 80)).mean())
