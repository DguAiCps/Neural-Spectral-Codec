#!/usr/bin/env python3
"""Convert the reported u512 checkpoints (seeds 4, 5, 6) into clean state dicts assets/weights/s{4,5,6}.pth and copy the
frozen loss calibration into assets/loss_calibration.json (not shipped).

    docker exec -w /workspace/Neural-Spectral-Codec ring_baseline \
        python3 release/cvpr2027_code/verify/convert_weights.py

Dropped tensors: the gate MLP (its last layer is zero, so the strength is -sigmoid(0) = -0.5 exactly; the reported
configuration freezes it), the input-statistics buffers of the 'log' input transform (unused in that mode), the sinusoid
frequency buffer (recomputed identically) and the similarity-edge row of the edge-type embedding (no similarity edges).
"""
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "assets/weights"
RUN = REPO / "results/pdv2_scratch_search_20261116/runs/x=log__n=ln__g=frozen__lr=1e-3__U=1536"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsd.model import EdgeEncoder, NSDRefiner  # noqa: E402

RENAME = {"input_proj.1.": "input_proj.", "input_norm.": "input_norm.", "batch_norms.": "layer_norms.",
          "edge_encoder.mlp.0.": "edge_encoder.mlp.0.", "edge_encoder.mlp.3.": "edge_encoder.mlp.2."}
CONV = {"W_q.": "query.", "W_k.": "key.", "W_v.": "value.", "bias_mlp.0.": "geometry.0.", "bias_mlp.2.": "geometry.2."}


def convert(state: dict) -> dict:
    out = {}
    assert not state["gate.2.weight"].any() and not state["gate.2.bias"].any()
    assert torch.equal(state["edge_encoder.rot_encoder.freqs"].cpu(), EdgeEncoder().freqs)
    for k, v in state.items():
        if k.startswith(("gate.", "input_proj.0.")) or k == "edge_encoder.rot_encoder.freqs":
            continue
        if k == "edge_encoder.type_embed.weight":
            out["edge_encoder.type_embedding.weight"] = v.clone()
            continue
        if k.startswith("convs."):
            layer, rest = k[len("convs."):].split(".", 1)
            new = next(f"convs.{layer}.{b}{rest[len(a):]}" for a, b in CONV.items() if rest.startswith(a))
        else:
            new = next(b + k[len(a):] for a, b in RENAME.items() if k.startswith(a))
        out[new] = v.detach().cpu().clone()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fit = json.loads((REPO / "results/pdv2_scratch_pilot_20261116/step2/loss_fit.json").read_text())["fit"]
    loss = dict(mean=fit["mean"][0], scale=fit["scale"][0], slope=fit["coefficients"][0], intercept=fit["intercept"])
    (OUT.parent / "loss_calibration.json").write_text(json.dumps(loss, indent=1) + "\n")
    for seed in (4, 5, 6):
        ckpt = torch.load(RUN / f"s{seed}" / "u512.pth", map_location="cpu", weights_only=False)
        state = convert(ckpt["model_state_dict"])
        net = NSDRefiner()
        net.load_state_dict(state, strict=True)
        torch.save(net.state_dict(), OUT / f"s{seed}.pth")
        print(seed, sum(v.numel() for v in state.values()), "parameters")


if __name__ == "__main__":
    main()
