"""Scratch: tools/measure_cost.encode against nsd.encoding.encode_scan and the encoded file (not shipped)."""
import os, sys, time
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd.encoding import encode_scan  # noqa
from nsd.data import open_sequence  # noqa
import measure_cost as M  # noqa
step = int(sys.argv[1])
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    scan_ids, d_all, z_all = s["scan_ids"], s["d"], s["z"]
seq = open_sequence("mulran", "/workspace/data/mulran", "Sejong01")
t0 = time.time()
n = bad_pkg = bad_file = pkg_vs_file = 0
for t in range(0, len(scan_ids), step):
    p = seq.points(int(scan_ids[t]))
    d1, z1 = M.encode(p, "mulran")
    d0, z0 = encode_scan(p, "mulran")
    n += 1
    bad_pkg += not (np.array_equal(d1, d0) and np.array_equal(z1, z0))
    bad_file += not (np.array_equal(d1, d_all[t]) and np.array_equal(z1, z_all[t]))
    pkg_vs_file += not (np.array_equal(d0, d_all[t]) and np.array_equal(z0, z_all[t]))
print("scans", n, "tool!=package", bad_pkg, "tool!=file", bad_file, "package!=file", pkg_vs_file, "time", time.time() - t0)
