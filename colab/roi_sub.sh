#!/usr/bin/env bash
# Encode an ROI variant at higher CRF, then fit the sub-pixel side channel.
# usage: WORK_DIR=/content/comma_work bash colab/roi_sub.sh <base_tag> <w> <h> <crf> <preset> <grain> <sc_tag>
set -uo pipefail
cd "$(dirname "$0")/.."
WORK_DIR="${WORK_DIR:-/content/comma_work}"
BASE_TAG="${1:?base tag}"
W="${2:?w}"; H="${3:?h}"; CRF="${4:?crf}"; PRESET="${5:?preset}"; GRAIN="${6:?grain}"
SC_TAG="${7:?sidechannel tag}"
set -e
python3 -u colab/pipeline.py roi --work-dir "$WORK_DIR" --tag "$BASE_TAG" \
  --width "$W" --height "$H" --crf "$CRF" --preset "$PRESET" --grain "$GRAIN"
python3 -u colab/pipeline.py sidechannel --work-dir "$WORK_DIR" \
  --mkv "$WORK_DIR/candidates/roi_${BASE_TAG}.mkv" --tag "$SC_TAG"
