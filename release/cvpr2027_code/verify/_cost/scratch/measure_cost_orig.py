#!/usr/bin/env python3
"""Measure the cost of NSD when keyframes arrive one at a time (cost columns of Table 1).

    python tools/encode_sequence.py --dataset mulran --root MulRan --sequence Sejong01 --out encoded/mulran_Sejong01.npz
    python tools/measure_cost.py --dataset mulran --root MulRan --sequence Sejong01 \
        --encoded encoded/mulran_Sejong01.npz --weights assets/weights/s4.pth [--n-map 10000]

The map is first filled with the keyframes of the encoded file. Then 96 keyframes arrive one by one, and the same
96 arrivals are repeated three times. The first query sees ``--n-map`` eligible candidates. Each arrival t runs

    encode   raw scan -> spectral key d and complex DFT features z
    update   add the place to both indexes and recompute the refined spectra of keyframes t-10..t from the
             window t-20..t (the spectrum of t-10 is final from this arrival on)
    query    decide q = t - 15: candidate search over j <= q - 30, alignment, temporal evidence, acceptance score

Scans are held in memory; reading from disk, LiDAR odometry and the wait for the 15 later keyframes are not timed.
After the timing, the returned places and scores are compared with the full-sequence computation of
``nsd.model.refine`` and ``nsd.matching.match_sequence``.

Resident state counts what stays in memory per place (r, m, refined spectrum, pose, arc length), the last 21 raw
(d, z) used by the refining window, and the constants (network and assets).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from nsd import deterministic, index, matching  # noqa: E402
from nsd.data import DATASETS, open_sequence  # noqa: E402
from nsd.encoding import encode_scan  # noqa: E402
from nsd.model import WINDOW, build_graph, load_refiner, odometry_yaw, refine  # noqa: E402

ARRIVALS = 96
REPETITIONS = 3
WARMUP = 12
RAW = 4 * WINDOW + 1          # raw (d, z) kept for the refining window t-20..t
PROVISIONAL = 2 * WINDOW + 1  # refined spectra rewritten at each arrival: t-10..t


class OnlineNSD:
    """State of the online method. All arrays are preallocated; rows [0, n) are in use."""

    def __init__(self, net, assets: dict, capacity: int, device: str) -> None:
        self.net, self.assets, self.device = net, assets, device
        self.r = np.zeros((capacity, 288), np.float32)
        self.m = np.zeros((capacity, 128), np.float32)
        self.z_refined = np.zeros((capacity, 16, 8), np.complex64)
        self.poses = np.zeros((capacity, 4, 4), np.float64)
        self.travel = np.zeros(capacity, np.float64)
        self.d_raw = np.zeros((RAW, 288), np.float32)
        self.z_raw = np.zeros((RAW, 16, 8), np.complex64)
        self.n = 0

    def fill(self, d: np.ndarray, z: np.ndarray, poses: np.ndarray) -> None:
        """Initial map from already encoded keyframes."""
        n = len(d)
        self.r[:n] = index.remetric_key(d, self.assets["remetric_weights"])
        self.m[:n] = index.aux_magnitude_index(z)
        self.z_refined[:n] = refine(self.net, d, z, poses)
        self.poses[:n], self.travel[:n] = poses, matching.arc_length(poses)
        self.d_raw[:], self.z_raw[:] = d[-RAW:], z[-RAW:]
        self.n = n

    def update(self, d: np.ndarray, z: np.ndarray, pose: np.ndarray) -> None:
        t = self.n
        self.r[t] = index.remetric_key(d[None], self.assets["remetric_weights"])[0]
        self.m[t] = index.aux_magnitude_index(z[None])[0]
        self.poses[t] = pose
        self.travel[t] = self.travel[t - 1] + np.linalg.norm(pose[:3, 3] - self.poses[t - 1, :3, 3])
        self.d_raw[:-1], self.z_raw[:-1] = self.d_raw[1:], self.z_raw[1:]
        self.d_raw[-1], self.z_raw[-1] = d, z
        self.n = t + 1
        window = self.poses[self.n - RAW:self.n]
        with torch.no_grad():
            graph = build_graph(self.d_raw, self.z_raw, window, device=self.device)
            # The transport yaw is measured from the first keyframe of the sequence, not of the window.
            yaw = odometry_yaw(np.concatenate((self.poses[:1], window)))[1:]
            phase = np.exp(1j * yaw[:, None] * np.arange(1, 9)[None]).astype(np.complex64)
            graph["phase"] = torch.from_numpy(phase).to(self.device)
            self.z_refined[self.n - PROVISIONAL:self.n] = self.net(graph)[-PROVISIONAL:].cpu().numpy()

    def query(self, q: int) -> tuple:
        """Returned place and acceptance score of query q; reads rows up to q + 5 only."""
        ids = index.candidates(self.r, self.m, q)
        rows = np.r_[ids, q]
        best = matching.returned_place(self.r[rows], self.m[rows], matching.alignment_bank(self.z_refined[rows]),
                                       len(ids), np.arange(len(ids)), self.assets["fusion_weights"])
        j = int(ids[best])
        plan = matching.temporal_plan(self.travel[:self.n], [q], [j])
        frames, local = np.unique(np.r_[plan["query"].ravel(), plan["candidate"].ravel()], return_inverse=True)
        local = local.reshape(2, *plan["query"].shape)
        with torch.no_grad():
            banks = matching.acceptance_banks(torch.from_numpy(self.z_refined[frames]).to(self.device),
                                              self.assets["whitening_matrix"])
            chunk = {"query": torch.from_numpy(local[0]).to(self.device),
                     "candidate": torch.from_numpy(local[1]).to(self.device),
                     "weight": torch.from_numpy(plan["weight"]).to(self.device)}
            score = matching.temporal_score(banks, chunk, self.assets["whitened_mix"],
                                            self.assets["score_calibration"])
        return j, float(score[0])

    def resident_bytes(self) -> dict:
        per_place = sum(a[:self.n].nbytes for a in (self.r, self.m, self.z_refined, self.poses, self.travel))
        constants = sum(p.numel() * p.element_size() for p in self.net.state_dict().values())
        constants += self.assets["remetric_weights"].nbytes + self.assets["whitening_matrix"].nbytes
        return {"places": per_place, "raw_window": self.d_raw.nbytes + self.z_raw.nbytes, "constants": constants}


def clock(device: str) -> float:
    if device != "cpu":
        torch.cuda.synchronize()
    return time.perf_counter()


def summary(ms: list) -> dict:
    return {"mean": round(float(np.mean(ms)), 4), "p95": round(float(np.percentile(ms, 95)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--root", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--encoded", required=True, type=Path, help="file written by tools/encode_sequence.py")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--assets", default=str(PKG / "assets"))
    ap.add_argument("--n-map", type=int, default=10000, help="eligible candidates of the first timed query")
    ap.add_argument("--device", default="cpu", help="device of the network and of the acceptance score")
    ap.add_argument("--out", type=Path, help="write the result as JSON")
    args = ap.parse_args()

    deterministic()
    assets = matching.load_assets(args.assets)
    net = load_refiner(args.weights, args.device)
    with np.load(args.encoded) as s:
        scan_ids, d, z, poses = s["scan_ids"], s["d"], s["z"], s["poses"]
    first = args.n_map + index.MIN_GAP - 1 + matching.LAG     # arrival whose query sees n_map candidates
    last = first + ARRIVALS
    assert last <= len(d), f"the sequence has {len(d)} keyframes, {last} are needed"
    seq = open_sequence(args.dataset, args.root, args.sequence)
    scans = {t: seq.points(int(scan_ids[t])) for t in range(first - WARMUP, last)}

    state = OnlineNSD(net, assets, last, args.device)
    state.fill(d[:first - WARMUP], z[:first - WARMUP], poses[:first - WARMUP])

    def arrive(t: int) -> tuple:
        t0 = clock(args.device)
        dt, zt = encode_scan(scans[t], args.dataset)
        t1 = clock(args.device)
        state.update(dt, zt, poses[t])
        t2 = clock(args.device)
        returned, score = state.query(t - matching.LAG)
        t3 = clock(args.device)
        assert np.array_equal(dt, d[t]) and np.array_equal(zt, z[t]), "encoding differs from the encoded file"
        return returned, score, 1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2)

    for t in range(first - WARMUP, first):
        arrive(t)
    start = (state.d_raw.copy(), state.z_raw.copy())
    ledgers, times = [], {"encode": [], "state_update": [], "query": []}
    for _ in range(REPETITIONS):
        state.n, state.d_raw[:], state.z_raw[:] = first, start[0], start[1]
        rows = [arrive(t) for t in range(first, last)]
        ledgers.append([(row[0], row[1]) for row in rows])
        for key, column in zip(times, (2, 3, 4)):
            times[key] += [row[column] for row in rows]
    times["update"] = [a + b for a, b in zip(times["encode"], times["state_update"])]
    times["processing"] = [a + b for a, b in zip(times["update"], times["query"])]

    # Full-sequence reference on the same keyframes.
    z_full = refine(net, d[:last], z[:last], poses[:last])
    reference = matching.match_sequence(d[:last], z[:last], z_full, poses[:last], assets, args.device)
    queries = np.arange(first, last) - matching.LAG
    ref_returned = reference["returned"][queries - index.MIN_GAP]
    ref_score = reference["score"][queries - index.MIN_GAP]
    final = last - 2 * WINDOW                                 # refined spectra [0, final) no longer change
    check = {"refined_max_abs_diff": float(np.abs(state.z_refined[:final] - z_full[:final]).max()),
             "returned_equal": all([j for j, _ in run] == ref_returned.tolist() for run in ledgers),
             "score_max_abs_diff": max(float(np.abs(np.array([s for _, s in run]) - ref_score).max())
                                       for run in ledgers)}

    resident = state.resident_bytes()
    total = sum(resident.values())
    result = {"sequence": f"{args.dataset}/{args.sequence}", "n_map": args.n_map, "device": args.device,
              "arrivals": ARRIVALS, "repetitions": REPETITIONS, "places_at_end": state.n,
              "ms": {k: summary(v) for k, v in times.items()},
              "resident_bytes": dict(resident, total=total),
              "resident_mb": round(total / 1e6, 3),
              "resident_kb_per_place": round(total / 1e3 / (queries[-1] - index.MIN_GAP + 1), 3),
              "check": check}
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
