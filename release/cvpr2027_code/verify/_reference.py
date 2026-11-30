"""Import helper for the reference research code (not shipped).

Imports the reference modules read-only. If CUDA is unavailable the reference's hard-coded ``.cuda()`` / ``map_location="cuda"``
calls are redirected to the CPU *inside this process only*, so reference and clean code run on the same device.
Determinism settings follow the reference training entry (deterministic algorithms, TF32 off, 4 CPU threads).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RELEASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RELEASE), str(REPO / "scripts"), str(REPO / "src")]
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"

if not CUDA:
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
    _load = torch.load

    def _cpu_load(*a, **k):
        k["map_location"] = "cpu"
        return _load(*a, **k)

    torch.load = _cpu_load
    import torch_geometric.data as _pyg_data
    _pyg_data.Data.cuda = lambda self, *a, **k: self

import _pdv2_scratch_search_20261116 as S  # noqa: E402

P = S.P
CFG = "x=log__n=ln__g=frozen__lr=1e-3__U=1536"


def configure() -> None:
    P.e.configure()  # reference: set_num_threads(1), TF32 off, deterministic algorithms
    torch.set_num_threads(4)
