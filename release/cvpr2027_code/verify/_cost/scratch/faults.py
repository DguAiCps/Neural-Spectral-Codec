"""Scratch: minor page faults and time per stage with the current tool (not shipped)."""
import os, sys, time, resource
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd import deterministic, index, matching  # noqa
from nsd.data import open_sequence  # noqa
from nsd.model import load_refiner  # noqa
import measure_cost as M  # noqa
if len(sys.argv) > 1 and sys.argv[1] == "mallopt":
    import ctypes
    libc = ctypes.CDLL("libc.so.6")
    print("mallopt", libc.mallopt(-1, 1 << 30), libc.mallopt(-3, 1 << 25))
deterministic()
assets = matching.load_assets(PKG / "assets")
net = load_refiner(PKG / "assets/weights/s4.pth", "cpu")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    scan_ids, d, z, poses = s["scan_ids"], s["d"], s["z"], s["poses"]
first = 10000 + 29 + 15
last = first + 96
seq = open_sequence("mulran", "/workspace/data/mulran", "Sejong01")
scans = {t: seq.points(int(scan_ids[t])) for t in range(first - 12, last)}
state = M.OnlineNSD(net, assets, last, "cpu")
state.fill(d[:first - 12], z[:first - 12], poses[:first - 12])
def flt():
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt
rows = []
for rep in range(4):
    state.n = first - 12 if rep == 0 else first
    if rep == 0:
        rng = range(first - 12, first)
    else:
        rng = range(first, last)
    for t in rng:
        f0 = flt(); t0 = time.perf_counter()
        dt, zt = M.encode(scans[t], "mulran")
        t1 = time.perf_counter(); f1 = flt()
        state.update(dt, zt, poses[t])
        t2 = time.perf_counter(); f2 = flt()
        state.query(t - 15)
        t3 = time.perf_counter(); f3 = flt()
        if rep > 0:
            rows.append((f1 - f0, f2 - f1, f3 - f2, 1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2)))
    if rep == 0:
        start = (state.d_raw.copy(), state.z_raw.copy())
    state.d_raw[:], state.z_raw[:] = start
a = np.array(rows)
print("faults/arrival encode %.1f update %.1f query %.1f" % tuple(a[:, :3].mean(0)))
print("ms encode %.4f update %.4f query %.4f total %.4f" % (*a[:, 3:].mean(0), a[:, 3:].sum(1).mean()))
