"""Scratch: time the parts of encode_scan on MulRan scans (not shipped)."""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG))
from nsd import encoding as E  # noqa
from nsd.data import open_sequence  # noqa

with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    scan_ids = s["scan_ids"]
seq = open_sequence("mulran", "/workspace/data/mulran", "Sejong01")
scans = [seq.points(int(scan_ids[t])) for t in range(10044, 10044 + 96)]
print("points", np.mean([len(p) for p in scans]), scans[0].dtype, scans[0].strides)


def bench(name, fn, reps=3):
    for p in scans[:10]:
        fn(p)
    ts = []
    for _ in range(reps):
        for p in scans:
            t0 = time.perf_counter()
            fn(p)
            ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms")


el = E.ELEVATION_RANGE_DEG["mulran"]
bench("encode_scan", lambda p: E.encode_scan(p, "mulran"))
bench("spectral_key", lambda p: E.spectral_key(p, "mulran"))
bench("complex_features", lambda p: E.complex_features(p))
bench("  _finite_xyz", lambda p: E._finite_xyz(p))
bench("  range_image", lambda p: E.range_image(p, el))
imgs = {id(p): E.range_image(p, el) for p in scans}
bench("  fill_empty_cells", lambda p: E.fill_empty_cells(imgs[id(p)]))
filled = {id(p): E.fill_empty_cells(imgs[id(p)]) for p in scans}
bench("  row_dft_magnitudes", lambda p: E.row_dft_magnitudes(filled[id(p)]))
mags = {id(p): E.row_dft_magnitudes(filled[id(p)]) for p in scans}
bench("  octave_band_statistics", lambda p: E.octave_band_statistics(mags[id(p)]))
bench("  max_height_bev", lambda p: E.max_height_bev(p))
bevs = {id(p): E.max_height_bev(p) for p in scans}
bench("  average_rings", lambda p: E.average_rings(bevs[id(p)]))
bins = {id(p): E.average_rings(bevs[id(p)]) for p in scans}
bench("  low_frequency_coefficients", lambda p: E.low_frequency_coefficients(bins[id(p)]))


def azim(p):
    x, y, z = E._finite_xyz(p)
    return E._azimuth(x, y)


def elev(p):
    x, y, z = E._finite_xyz(p)
    return np.arctan2(z, np.sqrt(x ** 2 + y ** 2))


bench("  finite+azimuth", azim)
bench("  finite+elevation", elev)


def minat(p):
    x, y, z = E._finite_xyz(p)
    idx = (np.arange(len(x)) * 7) % 5760
    image = np.full(5760, np.inf, np.float32)
    np.minimum.at(image, idx, x)


bench("  finite+minimum.at", minat)
print("empty-cell rows needing interp:", np.mean([((imgs[id(p)] > 0).any(1) & ~(imgs[id(p)] > 0).all(1)).sum() for p in scans]))
