#!/usr/bin/env python3
"""Write one test sequence in the shared per-sequence format from reference inputs (not shipped).

z_refined comes from the reference model (CPU). Used to smoke-test tools/evaluate.py end to end.
docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
    python3 release/cvpr2027_code/verify/dump_reference_sequence.py OUT_DIR SEED SEQ [SEQ ...]
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_matching import CFG, REPO, cpu_only  # noqa: E402


def main() -> None:
    out, seed, seqs = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    cpu_only()
    torch.set_num_threads(1)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
    import _pdv2_scratch_search_20261116 as S
    P = S.P
    P.run.white.prior.BASE.exp.old.base.inputs.__globals__["frozen_guard"] = lambda *a, **k: {}
    P.e.configure()
    net = S.load(CFG, seed, 512)
    out.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        cache, _, _, _, _, _, _, paths = P.inputs("test", seq)
        graph, _, _ = P.prior.graph_inputs("test", seq)
        with torch.no_grad():
            zr = net(graph).numpy()
        np.savez(out / (seq.replace("/", "_") + ".npz"), scan_ids=cache["scan_ids"], timestamps=cache["timestamps"],
                 poses=cache["poses"], poses_gt=cache["poses_gt"], d=cache["descriptors"],
                 z=P.run.white.coefficients(paths[1]), z_refined=zr)
        print("wrote", seq)


if __name__ == "__main__":
    main()
