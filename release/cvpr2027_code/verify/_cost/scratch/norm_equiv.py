"""Scratch: is torch's norm over the 16 range bins equal to the sequential sum of squares? (not shipped)"""
import os, sys, time
from pathlib import Path
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import numpy as np
import torch
import torch.nn.functional as F
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG))
from nsd import deterministic, matching  # noqa
deterministic()
assets = matching.load_assets(PKG / "assets")
z_ref = torch.from_numpy(np.load(PKG / "verify/_cost/scratch/z_refined_full.npy"))
with torch.no_grad():
    banks = matching.acceptance_banks(z_ref, assets["whitening_matrix"])  # [N, 2, 16, 8]
    bad = 0
    for b in range(2):
        grid = torch.fft.irfft(F.pad(banks[:, b], (1, 22)), n=60, dim=-1)       # [N, 16, 60]
        ref = grid.norm(dim=1, keepdim=True)
        alt = (grid * grid).sum(1, keepdim=True).sqrt()
        bad += int((ref != alt).sum())
        print("bank", b, "elements", ref.numel(), "mismatches", int((ref != alt).sum()))
    # random data over a wide dynamic range, several shapes
    g = torch.Generator().manual_seed(0)
    for shape in [(1000, 16, 60), (2, 22, 16, 60), (7, 16, 61), (5000, 16, 60)]:
        x = torch.randn(shape, generator=g) * torch.exp(3 * torch.randn(shape, generator=g))
        dim = len(shape) - 2
        ref = x.norm(dim=dim, keepdim=True)
        alt = (x * x).sum(dim, keepdim=True).sqrt()
        print(shape, "mismatches", int((ref != alt).sum()), "of", ref.numel())
    # timing
    x = torch.fft.irfft(F.pad(banks[:22].transpose(0, 1).contiguous(), (1, 22)), n=60, dim=-1)
    for name, fn in [("norm", lambda: x.norm(dim=2, keepdim=True)), ("sumsq", lambda: (x * x).sum(2, keepdim=True).sqrt())]:
        for _ in range(50): fn()
        t0 = time.perf_counter()
        for _ in range(1000): fn()
        print(name, (time.perf_counter() - t0), "ms per call")
    # einsum vs explicit bmm
    W = torch.as_tensor(assets["whitening_matrix"]).to(torch.complex64)
    zz = z_ref[:5000]
    e = torch.einsum("kij,njk->nik", W, zz)
    m1 = torch.matmul(W, zz.permute(2, 1, 0)).permute(2, 1, 0)
    print("einsum vs matmul equal", torch.equal(e, m1))
    zs = z_ref[:22]
    for name, fn in [("einsum", lambda: torch.einsum("kij,njk->nik", W, zs)), ("matmul", lambda: torch.matmul(W, zs.permute(2, 1, 0)).permute(2, 1, 0))]:
        for _ in range(50): fn()
        t0 = time.perf_counter()
        for _ in range(1000): fn()
        print(name, (time.perf_counter() - t0), "ms per call")
