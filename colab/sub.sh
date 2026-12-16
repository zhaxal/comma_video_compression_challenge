#!/usr/bin/env bash
# Run the (new) sub-pixel side-channel stage for one stored stream.
# usage: WORK_DIR=/content/comma_work bash colab/sub.sh <mkv> <tag>
set -uo pipefail
cd "$(dirname "$0")/.."
WORK_DIR="${WORK_DIR:-/content/comma_work}"
MKV="${1:?usage: sub.sh <mkv> <tag>}"
TAG="${2:?usage: sub.sh <mkv> <tag>}"
python3 -u colab/pipeline.py sidechannel --work-dir "$WORK_DIR" --mkv "$MKV" --tag "$TAG"
