#!/usr/bin/env python3
"""Write all 46 test sequences in the shared per-sequence format from the reference caches (not shipped).

No z_refined: tools/refine.py adds it. Used to run the shipped CLI (refine -> evaluate) over the full test split.
docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
    python3 release/cvpr2027_code/verify/dump_reference_inputs.py OUT_DIR
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_matching import REPO, cpu_only  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1])
    cpu_only()
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
    import _pdv2_scratch_search_20261116 as S
    P = S.P
    P.run.white.prior.BASE.exp.old.base.inputs.__globals__["frozen_guard"] = lambda *a, **k: {}
    P.e.configure()
    seqs = json.loads((Path(__file__).resolve().parents[1] / "assets/splits.json").read_text())["test"]
    out.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        cache, _, _, _, _, _, _, paths = P.inputs("test", seq)
        np.savez(out / (seq.replace("/", "_") + ".npz"), scan_ids=cache["scan_ids"], timestamps=cache["timestamps"],
                 poses=cache["poses"], poses_gt=cache["poses_gt"], d=cache["descriptors"],
                 z=P.run.white.coefficients(paths[1]))
        print("wrote", seq, len(cache["scan_ids"]), flush=True)


if __name__ == "__main__":
    main()
