"""Scratch: azimuth only on the points a projection uses (not shipped)."""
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
    scan_ids, d_all, z_all = s["scan_ids"], s["d"], s["z"]
seq = open_sequence("mulran", "/workspace/data/mulran", "Sejong01")
ts = list(range(10044, 10044 + 96))
scans = [seq.points(int(scan_ids[t])) for t in ts]

def enc_used(points, dataset="mulran"):
    x, y, z = E._finite_xyz(points)
    horizontal_sq = x ** 2 + y ** 2
    horizontal = np.sqrt(horizontal_sq)
    rng = np.sqrt(horizontal_sq + z ** 2)
    in_image = (rng >= E.MIN_RANGE_M) & (rng <= E.MAX_RANGE_M) & np.isfinite(rng)
    in_bev = (horizontal >= E.BEV_MIN_RANGE_M) & (horizontal < E.BEV_MAX_RANGE_M) & (z > E.BEV_MIN_HEIGHT_M)
    used = in_image | in_bev
    azimuth = np.zeros(len(x), np.float32)
    azimuth[used] = E._azimuth(x[used], y[used])
    elevation = np.arctan2(z[in_image], horizontal[in_image])
    low, high = np.deg2rad(E.ELEVATION_RANGE_DEG[dataset][0]), np.deg2rad(E.ELEVATION_RANGE_DEG[dataset][1])
    row = np.clip(np.floor((elevation - low) / (high - low) * E.N_ROWS).astype(int), 0, E.N_ROWS - 1)
    col = np.clip(np.floor(azimuth[in_image] / (2 * np.pi) * E.N_AZIMUTH).astype(int), 0, E.N_AZIMUTH - 1)
    image = np.full(E.N_ROWS * E.N_AZIMUTH, np.inf, dtype=np.float32)
    np.minimum.at(image, row * E.N_AZIMUTH + col, rng[in_image])
    image[image == np.inf] = 0.0
    image = E.fill_empty_cells(image.reshape(E.N_ROWS, E.N_AZIMUTH))
    d = E.octave_band_statistics(E.row_dft_magnitudes(image))
    n_rings = int(E.BEV_MAX_RANGE_M - E.BEV_MIN_RANGE_M)
    ring = np.clip(np.floor(horizontal[in_bev] - E.BEV_MIN_RANGE_M).astype(int), 0, n_rings - 1)
    sector = np.clip(np.floor(azimuth[in_bev] / (2 * np.pi) * E.BEV_SECTORS).astype(int), 0, E.BEV_SECTORS - 1)
    bev = np.zeros(n_rings * E.BEV_SECTORS, dtype=np.float32)
    np.maximum.at(bev, ring * E.BEV_SECTORS + sector, z[in_bev].astype(np.float32))
    features = E.low_frequency_coefficients(E.average_rings(bev.reshape(n_rings, E.BEV_SECTORS)))
    return d, features

ok = all(np.array_equal(enc_used(p)[0], d_all[t]) and np.array_equal(enc_used(p)[1], z_all[t]) for p, t in zip(scans, ts))
print("bitwise", ok)
for name, fn in [("tool encode", lambda p: M.encode(p, "mulran")), ("used-only azimuth", enc_used), ("package", lambda p: E.encode_scan(p, "mulran"))]:
    for p in scans[:10]: fn(p)
    t0 = time.perf_counter()
    for _ in range(5):
        for p in scans: fn(p)
    print(name, 1e3 * (time.perf_counter() - t0) / (5 * len(scans)))
