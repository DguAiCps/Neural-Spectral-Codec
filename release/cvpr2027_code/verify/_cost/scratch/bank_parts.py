"""Scratch: time the parts of nsd.matching.alignment_bank (not shipped)."""
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np

PKG = Path(__file__).resolve().parents[3]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy")
rows = np.sort(np.random.default_rng(0).choice(10000, 198, replace=False))


def bench(name, fn, reps=500):
    for _ in range(20):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    print(f"{name:40s} {1e3*np.mean(ts):8.4f} ms  (median {1e3*np.median(ts):.4f})")


z = z_ref[rows]
spectrum = np.zeros((len(z), 16, 31), np.complex64)
spectrum[:, :, 1:9] = z


def fill():
    s = np.zeros((len(z), 16, 31), np.complex64)
    s[:, :, 1:9] = z
    return s


bench("gather z_ref[rows]", lambda: z_ref[rows])
bench("spectrum fill", fill)
bench("norm", lambda: np.clip(np.linalg.norm(np.abs(z).reshape(len(z), -1), axis=1), 1e-8, None))
bench("irfft", lambda: np.fft.irfft(spectrum, n=60, axis=-1))
grid = np.fft.irfft(spectrum, n=60, axis=-1)
print(grid.dtype)
bench("astype", lambda: grid.astype(np.float32))
bench("column_norm", lambda: np.linalg.norm(grid, axis=1, keepdims=True))
cn = np.linalg.norm(grid, axis=1, keepdims=True)
bench("column_norm alt", lambda: np.sqrt(np.add.reduce(grid * grid, axis=1, keepdims=True)))
print("alt equal", np.array_equal(cn, np.sqrt(np.add.reduce(grid * grid, axis=1, keepdims=True))))
bench("columns div", lambda: grid / np.clip(cn, 1e-8, None))
cols = grid / np.clip(cn, 1e-8, None)
bench("rfft columns", lambda: np.fft.rfft(cols, axis=-1))
bench("rfft columns astype", lambda: np.fft.rfft(cols, axis=-1).astype(np.complex64))
valid = (cn[:, 0] > 1e-8).astype(np.float32)
bench("rfft valid", lambda: np.fft.rfft(valid, axis=-1).astype(np.complex64))
x = np.random.default_rng(1).standard_normal((3168, 60)).astype(np.float32)
bench("rfft 3168x60 f32", lambda: np.fft.rfft(x, axis=-1))
bench("rfft 3168x60 f64", lambda: np.fft.rfft(x.astype(np.float64), axis=-1))
sys.path.insert(0, str(PKG))
from nsd import matching  # noqa
bench("alignment_bank", lambda: matching.alignment_bank(z))
bench("rfft 3168x60 f32 again", lambda: np.fft.rfft(x, axis=-1))
bench("rfft cols again", lambda: np.fft.rfft(cols, axis=-1))
xc = np.ascontiguousarray(cols.reshape(-1, 60))
bench("rfft cols 2d", lambda: np.fft.rfft(xc, axis=-1))
bench("irfft spectrum again", lambda: np.fft.irfft(spectrum, n=60, axis=-1))
bench("irfft spectrum c128", lambda: np.fft.irfft(spectrum.astype(np.complex128), n=60, axis=-1))
print(np.__version__)
