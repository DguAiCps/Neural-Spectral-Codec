#!/usr/bin/env bash
# HeLiOS public-weight fine-tuning pilot supervisor (2026-11-08), server host side.
# external_pretrained_diagnostic track.  Own role lock /tmp/nsd_overnight_helios_finetune.lock
# (never the SeqOT lock).  One GPU stage at a time for this role, each resumable:
#   train lr1e-4 (10 ep) -> eval0 (author weights) -> evaluate lr1e-4 (ep 2..10)
#   -> train lr5e-5 (10 ep) -> evaluate lr5e-5 -> summary -> verify -> COMPUTE_DONE.json
# The official one-scan-per-forward recheck is NOT started here (pending, root schedules it).
# Usage: nohup setsid bash scripts/_helios_finetune_pilot_20261108.sh >> <W>/logs/supervisor.log 2>&1 &
set -u
REPO=/home/qkrrlans00/Neural-Spectral-Codec
W=$REPO/_external/overnight_repro_20261108/helios_finetune
PY=scripts/_helios_finetune_pilot_20261108.py
MAX_TRY=3              # first try + 2 retries
MIN_ROOT_FREE_GIB=35
MAX_OUT_GIB=5
cd "$REPO" || exit 1
mkdir -p "$W/logs"
exec 9>/tmp/nsd_overnight_helios_finetune.lock
flock -n 9 || { echo "$(date -u +%FT%TZ) lock held, exit"; exit 1; }
echo $$ > "$W/supervisor.pid"
DX=(docker exec -w /workspace/Neural-Spectral-Codec -e CUDA_VISIBLE_DEVICES=0 -e SEED=1
    -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ring_baseline python3 "$PY")
FAILED=()

log() { echo "$(date -u +%FT%TZ) $*"; }
state() {  # stage status note
  python3 - "$W/server_status.json" "$1" "$2" "$3" <<'EOF'
import json, sys, os, datetime
p, stage, status, note = sys.argv[1:]
d = json.load(open(p)) if os.path.exists(p) else {"history": []}
d.update(stage=stage, status=status, note=note, supervisor_pid=os.getppid(),
         time=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z")
d["history"] = (d.get("history", []) + [[d["time"], stage, status, note]])[-200:]
json.dump(d, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
EOF
}
guards() {  # min GPU0 free GiB
  while :; do
    free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    out=$(du -sBG "$W" | cut -f1 | tr -dc 0-9)
    gpu=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -dc 0-9) / 1024 ))
    [ "$free" -ge $MIN_ROOT_FREE_GIB ] && [ "$out" -le $MAX_OUT_GIB ] && [ "$gpu" -ge "$1" ] && return 0
    state "${STAGE:-guard}" waiting "root_free=${free}G out=${out}G gpu0_free=${gpu}G"
    log "guard wait: root_free=${free}G out=${out}G gpu0_free=${gpu}G"
    sleep 300
  done
}
trained() {  # cand -> max recorded epoch
  local r=$W/$1/train_record.json
  [ -f "$r" ] && python3 -c "import json;r=json.load(open('$r'));print(max([e['epoch'] for e in r['epochs']] or [0]))" || echo 0
}
train_cand() {
  local c=$1
  STAGE="train_$c"
  if [ "$(trained "$c")" -ge 10 ]; then log "$c already trained"; return 0; fi
  for t in $(seq 1 $MAX_TRY); do
    guards 20
    local res=""
    [ -f "$W/$c/run/resume.pth" ] && res="--resume"
    state "train_$c" running "try $t $res from epoch $(trained "$c")"
    log "train $c try $t $res"
    "${DX[@]}" train --cand "$c" $res >> "$W/logs/train_$c.log" 2>&1 && { log "ok train $c"; return 0; }
    log "FAIL train $c try $t"; state "train_$c" retry "try $t failed; see logs/train_$c.log"; sleep 120
  done
  FAILED+=("train_$c"); state "train_$c" failed "training failed $MAX_TRY times; next stage"; return 1
}
run_stage() {  # name cmd...
  local name=$1; shift
  STAGE=$name
  for t in $(seq 1 $MAX_TRY); do
    guards 8
    state "$name" running "try $t"; log "start $name try $t"
    "${DX[@]}" "$@" >> "$W/logs/$name.log" 2>&1 && { log "ok $name"; return 0; }
    log "FAIL $name try $t"; state "$name" retry "try $t failed; see logs/$name.log"; sleep 120
  done
  FAILED+=("$name"); state "$name" failed "failed $MAX_TRY times"; return 1
}

[ -f "$W/eval_config.txt" ] || cp "$REPO/_external/overnight_repro_20261108/helios_scratch/eval_config.txt" "$W/eval_config.txt"
state start running "supervisor up"
train_cand lr1e-4
run_stage eval0 eval0
run_stage eval_lr1e-4 evaluate --cand lr1e-4
train_cand lr5e-5
run_stage eval_lr5e-5 evaluate --cand lr5e-5
run_stage summary summary
run_stage verify verify
python3 - "$W" "${FAILED[*]:-}" <<'EOF'
import json, sys, os, datetime
w, failed = sys.argv[1], sys.argv[2].split()
s = json.load(open(f"{w}/val_summary.json")) if os.path.exists(f"{w}/val_summary.json") else {}
v = json.load(open(f"{w}/verify_ledgers.json")) if os.path.exists(f"{w}/verify_ledgers.json") else {}
ok = bool(s.get("complete")) and bool(v.get("all_ok")) and not failed
out = {"time": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
       "status": "complete" if ok else "incomplete_or_failed", "failed_stages": failed,
       "val_complete": s.get("complete"), "missing": s.get("missing"), "verify_all_ok": v.get("all_ok"),
       "pilot_best": s.get("pilot_best"), "label": "external_pretrained_diagnostic",
       "encode_batch": 32, "official_single_scan_recheck": "pending (root schedules; not started)"}
json.dump(out, open(f"{w}/COMPUTE_DONE.json" if ok else f"{w}/COMPUTE_FAILED.json", "w"), indent=1)
print(json.dumps(out))
EOF
if [ -f "$W/COMPUTE_DONE.json" ]; then state compute_done done "COMPUTE_DONE.json"; else state compute_failed failed "COMPUTE_FAILED.json failed=${FAILED[*]:-none}"; fi
log "supervisor finished"
