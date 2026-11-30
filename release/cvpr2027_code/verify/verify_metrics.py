#!/usr/bin/env python3
"""Check nsd.metrics against the reported main-table numbers (not shipped).

Reads the reference test ledgers of the reported model (seeds 4-6) and compares per-sequence, per-city,
6-city macro and seed-mean metrics with analysis/main/summary.json. Host python (numpy only):
    python3 release/cvpr2027_code/verify/verify_metrics.py
"""
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
sys.path.insert(0, str(PKG))
from nsd import metrics  # noqa: E402

TAG = "x=log__n=ln__g=frozen__lr=1e-3__U=1536@s{}@u512"
LEDGERS = REPO / "results/pdv2_scratch_search_20261116/ledgers/test"
SUMMARY = REPO / "results/pdv2_report_model_20261116/analysis/main/summary.json"


def main() -> None:
    ref = json.loads(SUMMARY.read_text())
    cities = json.loads((PKG / "assets/test_cities.json").read_text())
    worst, n_exact, n_total, macros = 0.0, 0, 0, []
    for seed in (4, 5, 6):
        case = ref["per_case"][f"diff_s{seed}"]
        per = {}
        for s in (s for v in cities.values() for s in v):
            with np.load(LEDGERS / s.replace("/", "_") / (TAG.format(seed) + ".npz")) as z:
                per[s] = metrics.sequence_metrics(z["min_past_gt_dist"], z["top1_geo_dist"], z["score"].astype(np.float64))
            want = case["sequences"][s]
            assert (per[s] is None) == (want is None), s
            if want is None:
                continue
            assert per[s]["n_pos"] == want["n_pos"], s
            for k in metrics.METRICS:
                n_total += 1
                n_exact += per[s][k] == want[k]
                worst = max(worst, abs(per[s][k] - want[k]))
        mac = metrics.macro(per, cities)
        macros.append(mac)
        for c, g in mac["groups"].items():
            for k in metrics.METRICS:
                n_total += 1
                n_exact += g[k] == case["groups"][c][k]
                worst = max(worst, abs(g[k] - case["groups"][c][k]))
        for k in metrics.METRICS:
            n_total += 1
            n_exact += mac["macro"][k] == case["macro"][k]
            worst = max(worst, abs(mac["macro"][k] - case["macro"][k]))
        print(f"seed {seed} macro %", {k: round(100 * mac["macro"][k], 3) for k in metrics.METRICS})
    mean = metrics.seed_mean(macros)
    for k in metrics.METRICS:
        n_total += 1
        n_exact += mean[k]["mean"] == ref["mean"]["diff"][k]
        worst = max(worst, abs(mean[k]["mean"] - ref["mean"]["diff"][k]))
    print("seed-mean 6-city macro %", {k: f"{100 * mean[k]['mean']:.3f}" for k in metrics.METRICS},
          "sd %", {k: f"{100 * mean[k]['sd']:.3f}" for k in metrics.METRICS})
    print("reference          %", {k: f"{100 * ref['mean']['diff'][k]:.3f}" for k in metrics.METRICS})
    print(f"bitwise-equal values: {n_exact}/{n_total}; max abs diff {worst:.3g}")
    assert n_exact == n_total


if __name__ == "__main__":
    main()
