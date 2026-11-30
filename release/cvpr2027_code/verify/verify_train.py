#!/usr/bin/env python3
"""Equivalence of nsd.train against the reference training loop (not shipped).

    docker exec -w /workspace/Neural-Spectral-Codec ring_baseline flock /tmp/nsd_native_reproduction_gpu0.lock \
        python3 release/cvpr2027_code/verify/verify_train.py --seed 4 --updates 512 --out release/cvpr2027_code/verify/out/verify_train_s4.json

Both loops start from the reference training inputs (train_inputs/*.pt graphs, step2 pools). The reference loop is
the body of the reference ``train`` (search script) run in-process without writing anything; the clean loop is
nsd.train.train. Reported: per-update loss / gradient-norm equality, final parameters clean vs reference rerun, and
both vs the stored checkpoint u{updates}.pth (trained on a different GPU type).
"""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import _reference as R
from convert_weights import RUN, convert
from nsd import train as T


def graph_dict(g) -> dict:
    return dict(d=g.x, edges=g.edge_index, geometry=g.edge_attr[:, :2].contiguous(), spectrum=g.spectrum,
                neighbour=g.transport_indices, mask=g.transport_mask, phase=g.transport_phase)


def reference_loop(seed: int, updates: int, graphs: dict, pools: dict) -> tuple:
    """Reference ``train`` body for cfg x=log__n=ln__g=frozen__lr=1e-3 (constant schedule, B=64), without saving."""
    S, P = R.S, R.P
    cfg = S.parse(R.CFG)
    _, lam = P.selected()
    fit = P.run.READ(P.OUT / "step2/loss_fit.json")["fit"]
    net = S.build(cfg, seed, S.xstats())
    for n_, p in net.named_parameters():
        p.requires_grad_(S.trainable(cfg, n_))
    with torch.no_grad():
        assert torch.equal(net(graphs[S.TRAIN[0]]), P.prior.filtered(graphs[S.TRAIN[0]], -0.5))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    plans = {s: {k: torch.from_numpy(d["plan_" + k]).cuda() for k in ("query", "candidate", "weight")} for s, d in pools.items()}
    losses, grads, done = [], [], 0
    for epoch in range(1, updates // 64 + 1):
        for ordinal, s in enumerate(S.TRAIN):
            data = pools[s]
            sets = [np.flatnonzero(data["eligible"] & (data["correct"] == c)) for c in (0, 1)]
            sets = [v for v in sets if len(v)]
            rng = np.random.default_rng((seed, epoch, ordinal))
            for _ in range(8):
                n = 64 // len(sets)
                chosen = rng.permutation(np.concatenate([rng.choice(v, n, replace=len(v) < n) for v in sets]))
                ix = torch.from_numpy(chosen).cuda()
                for group in opt.param_groups:
                    group["lr"] = S.lr_at(cfg, done)
                opt.zero_grad(set_to_none=True)
                z = net(graphs[s])
                value = P.score(z, {k: v[ix] for k, v in plans[s].items()}, lam)
                logit = (value - fit["mean"][0]) * fit["coefficients"][0] / fit["scale"][0] + fit["intercept"]
                loss = F.binary_cross_entropy_with_logits(logit, torch.from_numpy(data["correct"][chosen]).cuda().float())
                loss.backward()
                g = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                done += 1
                losses.append(float(loss.detach()))
                grads.append(float(g))
    return net, losses, grads


def param_diff(a: dict, b: dict) -> dict:
    out = {k: dict(bitwise=bool(torch.equal(a[k].cpu(), b[k].cpu())), max_abs=float((a[k].cpu() - b[k].cpu()).abs().max())) for k in b}
    return dict(all_bitwise=all(v["bitwise"] for v in out.values()), max_abs=max(v["max_abs"] for v in out.values()), per_tensor=out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--updates", type=int, default=512)
    ap.add_argument("--out")
    a = ap.parse_args()
    R.configure()
    S = R.S
    names = [s.replace("/", "_") for s in S.TRAIN]
    graphs = {s: torch.load(R.P.recal.OUT / "train_inputs" / (n + ".pt"), map_location="cuda", weights_only=False) for s, n in zip(S.TRAIN, names)}
    pools = {s: R.P.run.ARR(R.P.NEWPOOLS / "train" / n / "pool.npz") for s, n in zip(S.TRAIN, names)}

    ref_net, ref_loss, ref_grad = reference_loop(a.seed, a.updates, graphs, pools)
    ref_state = convert(ref_net.state_dict())
    del ref_net

    assets = R.RELEASE / "assets"
    matching = json.loads((assets / "matching.json").read_text())
    loss_cal = json.loads((assets / "loss_calibration.json").read_text())
    whitening = torch.from_numpy(np.load(assets / "whitening_matrix.npy"))
    log = []
    net = T.train([graph_dict(graphs[s]) for s in S.TRAIN], [pools[s] for s in S.TRAIN], a.seed, whitening,
                  matching["whitened_mix"], matching["score_calibration"], loss_cal, a.updates,
                  log=lambda u, l, g: log.append((l, g)))
    new_loss, new_grad = [x[0] for x in log], [x[1] for x in log]
    loss_equal = [x == y for x, y in zip(new_loss, ref_loss)]
    report = dict(
        device=R.DEVICE, gpu=torch.cuda.get_device_name() if R.CUDA else None, seed=a.seed, updates=a.updates,
        loss_bitwise_all=all(loss_equal), loss_first_mismatch=(loss_equal.index(False) if not all(loss_equal) else None),
        loss_max_abs=max(abs(x - y) for x, y in zip(new_loss, ref_loss)),
        grad_bitwise_all=all(x == y for x, y in zip(new_grad, ref_grad)),
        grad_max_rel=max(abs(x - y) / abs(y) for x, y in zip(new_grad, ref_grad)),
        grad_norm_max=dict(clean=max(new_grad), reference=max(ref_grad)),
        grad_first=dict(clean=new_grad[:4], reference=ref_grad[:4]),
        first_losses=dict(clean=new_loss[:10], reference=ref_loss[:10]),
        last_losses=dict(clean=new_loss[-5:], reference=ref_loss[-5:]),
        clean_vs_reference_rerun=param_diff(net.state_dict(), ref_state))
    stored = RUN / f"s{a.seed}" / f"u{a.updates}.pth"
    if stored.exists():
        stored_state = convert(torch.load(stored, map_location="cpu", weights_only=False)["model_state_dict"])
        report["reference_rerun_vs_stored"] = param_diff(ref_state, stored_state)
        report["clean_vs_stored"] = param_diff(net.state_dict(), stored_state)
    summary = {k: v for k, v in report.items() if k not in ("first_losses", "last_losses")}
    for k in ("clean_vs_reference_rerun", "reference_rerun_vs_stored", "clean_vs_stored"):
        if k in summary:
            summary[k] = {kk: vv for kk, vv in summary[k].items() if kk != "per_tensor"}
    print(json.dumps(summary, indent=1))
    print(json.dumps(report["first_losses"]))
    if a.out:
        report["losses"] = dict(clean=new_loss, reference=ref_loss)
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
