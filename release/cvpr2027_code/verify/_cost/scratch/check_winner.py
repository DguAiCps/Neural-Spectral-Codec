"""Scratch: tools/measure_cost.returned_place (summed cues) against match_sequence on every query (not shipped)."""
import os, sys, time
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG)); sys.path.insert(0, str(PKG / "tools"))
from nsd import index, matching  # noqa
import measure_cost as M  # noqa
assets = matching.load_assets(PKG / "assets")
with np.load(PKG / "verify/_cost/mulran_Sejong01.npz") as s:
    d, z = s["d"], s["z"]
z_ref = np.load(PKG / "verify/_cost/scratch/z_refined_full.npy")
ref = dict(np.load(PKG / "verify/_cost/scratch/match_full.npz"))
r = index.remetric_key(d, assets["remetric_weights"]); m = index.aux_magnitude_index(z)
W = assets["fusion_weights"]
flips, margins, cue_diff = [], [], [0.0, 0.0]
t0 = time.time()
for k, q in enumerate(ref["query"]):
    q = int(q)
    ids = index.candidates(r, m, q)
    bank = matching.alignment_bank(z_ref[np.r_[ids, q]])
    j = int(ids[M.returned_place((r[ids] @ r[q], m[ids] @ m[q]), bank, W)])
    if j != int(ref["returned"][k]):
        flips.append(q)
    # margin of the package's fused score and the cue differences
    loc = np.arange(len(ids))
    s0, c0 = matching.spectral_alignment(bank, len(ids), loc), matching.column_alignment(bank, len(ids), loc)
    spectrum, norm, (columns, mask) = bank
    n = len(ids)
    s1 = np.fft.irfft((spectrum[:n] * np.conj(spectrum[n])).sum(1), n=60, axis=-1).max(-1) / (norm[:n] * norm[n])
    cue_diff[0] = max(cue_diff[0], float(np.abs(s1 - s0).max()))
    fused = ((W[0] * matching.minmax(r[ids] @ r[q]) + W[1] * matching.minmax(m[ids] @ m[q])).astype(np.float32)
             + W[2] * matching.minmax(s0) + W[3] * matching.minmax(c0))
    top = np.sort(fused)[-2:]
    margins.append(float(top[1] - top[0]) if len(top) == 2 else np.inf)
margins = np.array(margins)
print("queries", len(ref["query"]), "flips", len(flips), flips[:10], "time", time.time() - t0)
print("spectral cue max diff", cue_diff[0])
print("fused top-2 margin: min %.3g, <1e-6: %d, <1e-5: %d, <1e-4: %d" % (margins.min(), (margins < 1e-6).sum(), (margins < 1e-5).sum(), (margins < 1e-4).sum()))
