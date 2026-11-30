#!/usr/bin/env python3
"""Copy the fixed constants used by nsd.index / nsd.matching / nsd.metrics into assets/ (not shipped).

Run from the repository root (host python is enough):
    python3 release/cvpr2027_code/verify/make_assets_m3.py
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    omega = np.load(REPO / "results/pdv2_spectral_keys_20261025/remetric_octave288.npy")
    np.save(ASSETS / "remetric_weights.npy", omega)

    whitening = np.load(REPO / "results/pdv2_spectral_whitening_20261026/statistics.npz")["full"]
    np.save(ASSETS / "whitening_matrix.npy", whitening)

    sel = json.loads((REPO / "results/pdv2_scratch_pilot_20261116/step1/selection.json").read_text())["selected"]
    fit = json.loads((REPO / "results/pdv2_diffattn_gate_learning_20261104/calibration_recenter.json").read_text())["spectral"]
    matching = {
        "fusion_weights": {"key": sel["weights"][0], "aux": sel["weights"][1],
                           "spectral_alignment": sel["weights"][2], "column_alignment": sel["weights"][3]},
        "whitened_mix": sel["lam"],
        "score_calibration": {"mean": fit["mean"][0], "scale": fit["scale"][0],
                              "slope": fit["coefficients"][0], "intercept": fit["intercept"]},
    }
    (ASSETS / "matching.json").write_text(json.dumps(matching, indent=1) + "\n")

    city = json.loads((REPO / "results/pdv2_scratch_pilot_20261116/defaultbn_3seed/city.json").read_text())
    test = json.loads((REPO / "results/pdv2_diffattn_contrast_test_20261104/protocol.json").read_text())["test"]
    assert sorted(s for v in city.values() for s in v) == sorted(test) and len(test) == 46
    (ASSETS / "test_cities.json").write_text(json.dumps(city, indent=1) + "\n")
    print("wrote", sorted(p.name for p in ASSETS.iterdir()))


if __name__ == "__main__":
    main()
