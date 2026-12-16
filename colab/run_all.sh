#!/usr/bin/env bash
# End-to-end driver: gt-cache -> sweep -> sidechannel -> roi -> sidechannel -> package.
# Resumable: stages skip work that already exists in WORK_DIR.
set -uo pipefail
cd "$(dirname "$0")/.."
WORK_DIR="${WORK_DIR:-/content/comma_work}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$WORK_DIR/candidates"

step () { echo; echo "###### STEP: $* $(date '+%H:%M:%S') ######"; "$@" || { echo "STEP FAILED: $*"; exit 1; }; }

step python3 -u colab/pipeline.py gt-cache   --work-dir "$WORK_DIR"
step python3 -u colab/pipeline.py sweep      --work-dir "$WORK_DIR"

BEST=$(python3 - <<'PY'
import json, os
wd = os.environ.get("WORK_DIR", "/content/comma_work")
best = None
p = os.path.join(wd, "results.jsonl")
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        if r.get("stage") == "sweep" and (best is None or r["score"] < best["score"]):
            best = r
print(best["tag"] if best else "")
PY
)
[ -z "$BEST" ] && { echo "no sweep candidate found"; exit 1; }
echo "best sweep candidate: $BEST"

step python3 -u colab/pipeline.py sidechannel --work-dir "$WORK_DIR" \
  --mkv "$WORK_DIR/candidates/$BEST.mkv" --tag "$BEST"

# ROI re-encode at the best candidate's params
params=$(python3 - "$WORK_DIR" "$BEST" <<'PY'
import json, sys, os
wd, tag = sys.argv[1], sys.argv[2]
for line in open(os.path.join(wd, "results.jsonl")):
    r = json.loads(line)
    if r.get("stage") == "sweep" and r.get("tag") == tag:
        print(r["w"], r["h"], r["crf"], r["preset"], r["grain"]); break
PY
)
read -r W H CRF PRESET GRAIN <<< "$params"
step python3 -u colab/pipeline.py roi --work-dir "$WORK_DIR" --tag "$BEST" \
  --width "$W" --height "$H" --crf "$CRF" --preset "$PRESET" --grain "$GRAIN"
step python3 -u colab/pipeline.py sidechannel --work-dir "$WORK_DIR" \
  --mkv "$WORK_DIR/candidates/roi_$BEST.mkv" --tag "roi_$BEST"

BESTSC=$(python3 - <<'PY'
import json, os
wd = os.environ.get("WORK_DIR", "/content/comma_work")
best = None
for line in open(os.path.join(wd, "results.jsonl")):
    r = json.loads(line)
    if r.get("stage") == "sidechannel" and (best is None or r["score"] < best["score"]):
        best = r
print(json.dumps(best) if best else "")
PY
)
[ -z "$BESTSC" ] && { echo "no sidechannel candidate"; exit 1; }
MKV=$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["mkv"])' <<< "$BESTSC")
SC=$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["sidechannel"])' <<< "$BESTSC")
echo "best sidechannel: $MKV (+ $SC)"

step python3 -u colab/pipeline.py package --work-dir "$WORK_DIR" \
  --name zhax_av1_sidechannel --mkv "$MKV" --sidechannel "$SC"

echo; echo "###### DONE $(date '+%H:%M:%S') ######"
echo "--- summary (best score per stage) ---"
python3 - "$WORK_DIR" <<'PY'
import json, sys, os
from collections import defaultdict
best = defaultdict(lambda: (1e9, None))
for line in open(os.path.join(sys.argv[1], "results.jsonl")):
    r = json.loads(line)
    sc = r.get("score", r.get("score_with_zip_size"))
    if sc is None: continue
    if sc < best[r["stage"]][0]: best[r["stage"]] = (sc, r.get("tag"))
for k, (v, tag) in best.items(): print(f"  {k:12s} best={v:.4f}  ({tag})")
PY
