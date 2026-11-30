#!/usr/bin/env python3
"""HeLiOS 모델 재시작 간격만 바꾼 실행의 특징·원장 동치를 확인한다."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "src")]
from _review_selection_bev import read, write, sha

OUT = ROOT / "results/pdv2_review_selection_full_20261105"
DEST = OUT / "helios_chunk_smoke"


def main() -> None:
    """동일1457개 batch1 추론과 전체1412질의 배열을 기존512간격과 비교한다."""
    import _review_selection_full_eval as evaluator

    plan = read(DEST / "plan.json")
    source = ROOT / plan["reference_record"]
    assert sha(source) == plan["reference_record_sha256"]
    reference = read(source)
    assert sha(OUT / "local_helios_plan.json") == plan["assignment_sha256"]
    configure = evaluator.configure

    def local_configure(method: str):
        result = configure(method)
        result.DATA = Path(read(OUT / "local_helios_inputs/plan.json")["target_container_root"])
        return result

    evaluator.configure = local_configure
    evaluator.folder = lambda method, seed, candidate, scope, role: DEST / "actual"
    args = argparse.Namespace(method="helios", seed=2, candidate=reference["candidate"]["id"],
        sequence="kitti/09", scope="retained", role="val", forward_budget=2048,
        query_budget=128, query_offset=0)
    tick = time.time()
    evaluator.main(args)
    actual_path = DEST / "actual/kitti_09.json"
    actual = read(actual_path)
    with np.load(ROOT / actual["ledger"]) as a, np.load(ROOT / reference["ledger"]) as b:
        fields = [key for key in a.files if key != "meta"]
        assert set(fields) == set(b.files) - {"meta"}
        for field in fields:
            np.testing.assert_array_equal(a[field], b[field])
        count = len(a["query_idx"])
    assert actual["audit"]["descriptor_sha256"] == reference["audit"]["descriptor_sha256"]
    write(DEST / "verified.json", dict(completed_unix=time.time(), accepted=True,
        plan_sha256=sha(DEST / "plan.json"), all_descriptor_bytes_exact=True,
        all_ledger_arrays_exact=True, query_count=count, original_forward_budget=512,
        actual_forward_budget=2048, official_call_group_scans=128, official_batch_size=1,
        fsync_interval_scans=128, actual_record_sha256=sha(actual_path),
        reference_record_sha256=sha(source), worker_elapsed_s=time.time()-tick,
        candidate_input_scorer_unchanged=True, not_efficiency_benchmark=True))
    print("CHUNK_EQUIVALENCE_ALL_EXACT", count, flush=True)


if __name__ == "__main__":
    main()
