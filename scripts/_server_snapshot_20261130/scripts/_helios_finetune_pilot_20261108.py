#!/usr/bin/env python3
"""HeLiOS public-weight fine-tuning pilot (2026-11-08).

external_pretrained_diagnostic: the author checkpoint
_external/HeLiOS/weights/HeLiOS.pth was pretrained on data that overlaps 18
test places (HeLiPR / MulRan Daejeon).  Results are a contaminated
diagnostic track and never overwrite the clean main results.

Reuses the scratch pilot (scripts/_helios_scratch_pilot_20261108.py, imported,
unchanged) and through it scripts/_helios_official_train.run_training
(official losses, augmentation, sampler, scheduler, resume.pth per epoch).
Only difference: after the official initialize_model_and_optimizer the
author state dict is strict-loaded into the model; the Adam optimizer and
scheduler are fresh.  On --resume run_training reloads resume.pth.

  candidate  lr     batch_size  batch_split_size  epochs  milestones
  lr1e-4     1e-4   2048        32                10      40, 70 (official)
  lr5e-5     5e-5   2048        32                10      40, 70 (official)

Validation: split-v2 VAL 9, family-macro R@1, the common B=32 pilot encoder
(S.eval_checkpoint) for epoch 0 (author weights) and epochs 2/4/6/8/10.
Ties -> earlier epoch, then candidate order.  The test set is not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _helios_scratch_pilot_20261108 as S  # noqa: E402

REPO = S.REPO
WORK = REPO / "_external/overnight_repro_20261108/helios_finetune"
AUTHOR = S.P.HELIOS / "weights/HeLiOS.pth"
EPOCH0 = "author_epoch0"
CANDIDATES = {"lr1e-4": 1e-4, "lr5e-5": 5e-5}
ORDER = ["lr1e-4", "lr5e-5"]
EPOCHS = 10
LABEL = "external_pretrained_diagnostic"

# point the imported scratch module at this role's folder (this process only)
S.WORK = WORK
S.CANDIDATES = CANDIDATES
S.ORDER = ORDER + [EPOCH0]
S.EPOCHS_INITIAL = EPOCHS
assert S.SPLIT == 32 and S.EVAL_EVERY == 2 and S.EVAL_BATCH == 32 and S.NUM_WORKERS == 2


def _hook_author_init(run_dir: Path):
    """Official initialize_model_and_optimizer, then strict-load the author weights."""
    import torch
    import training.trainer as T
    orig = T.initialize_model_and_optimizer

    def wrapped(params, device):
        model, opt, sch = orig(params, device)
        sd = torch.load(AUTHOR, map_location="cpu", weights_only=True)
        assert all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point())
        model.load_state_dict(sd, strict=True)
        h = S.state_hash(model.state_dict())
        assert h == S.state_hash(sd)
        info = {"author_checkpoint": str(AUTHOR), "file_sha256": S.P.sha256(AUTHOR),
                "state_sha256": h, "strict_load": True, "finite": True,
                "optimizer": "fresh Adam (official), no author optimizer state", "label": LABEL,
                "time": S.now()}
        S.wjson(run_dir / "init_state.json", info)
        print(f"===> author init {json.dumps(info)}", flush=True)
        n = [0]

        def post(o, *_):
            n[0] += 1
            print(f"===> optimizer step {n[0]} {S.now()}", flush=True)
        opt.register_step_post_hook(post)
        return model, opt, sch
    T.initialize_model_and_optimizer = wrapped


def cmd_train(cand: str, resume: bool):
    import torch
    S.TR.official_path()
    from misc.utils import TrainingParams
    torch.set_num_threads(2)
    S.mem_cap(S.TRAIN_MEM_GIB)
    d = S.cand_dir(cand)
    run_dir = d / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    params = TrainingParams(str(S.write_cand_config(cand, EPOCHS)), str(S.TR.MODEL_CONFIG))
    params.print()
    if not resume:
        _hook_author_init(run_dir)
    S.TR.run_training(params, run_dir, d / "train_record.json", resume=resume, device="cuda")


def cmd_eval0():
    out = WORK / EPOCH0 / "val" / "epoch000.json"
    rec = S.eval_checkpoint(AUTHOR, out)
    rec["label"] = LABEL
    S.wjson(out, rec)


def cmd_summary():
    rows = []
    for c in [EPOCH0] + ORDER:
        for p in sorted((WORK / c / "val").glob("epoch*.json")):
            r = json.loads(p.read_text())
            if r.get("finished"):
                rows.append({"candidate": c, "epoch": int(p.stem[5:]), "family_macro_r1": r["family_macro_r1"],
                             "sha256": r["sha256"], "checkpoint": r["checkpoint"],
                             "encode_batch": r["encode_batch"]})
    expected = [(EPOCH0, 0)] + [(c, e) for c in ORDER for e in S.epochs_to_eval(EPOCHS)]
    have = {(r["candidate"], r["epoch"]) for r in rows}
    order = [EPOCH0] + ORDER
    best = max(rows, key=lambda r: (r["family_macro_r1"], -r["epoch"], -order.index(r["candidate"]))) if rows else None
    s = {"label": LABEL, "time": S.now(), "encode_batch": S.EVAL_BATCH, "rows": rows,
         "missing": [list(x) for x in expected if x not in have], "complete": all(x in have for x in expected),
         "pilot_best": best, "rule": "max family-macro R@1 (B32 pilot encoder); ties -> earlier epoch, then "
         "epoch0/lr1e-4/lr5e-5; pilot only, official one-scan recheck required before adoption"}
    S.wjson(WORK / "val_summary.json", s)
    print(json.dumps(s, indent=1), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--cand", choices=ORDER, required=True)
    p.add_argument("--resume", action="store_true")
    sub.add_parser("eval0")
    p = sub.add_parser("evaluate")
    p.add_argument("--cand", choices=ORDER, required=True)
    sub.add_parser("summary")
    sub.add_parser("verify")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        cmd_train(a.cand, a.resume)
    elif a.cmd == "eval0":
        cmd_eval0()
    elif a.cmd == "evaluate":
        S.cmd_evaluate(a.cand, EPOCHS, follow=False)
    elif a.cmd == "summary":
        cmd_summary()
    elif a.cmd == "verify":
        S.cmd_verify()


if __name__ == "__main__":
    main()
