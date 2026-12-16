#!/usr/bin/env python3
"""Generate colab/comma_challenge.ipynb (run with system python3, stdlib only)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "comma_challenge.ipynb"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(True)}


cells = [
    md("""# comma video compression challenge — Colab pipeline

**Setup once:** `Runtime → Change runtime type → Hardware accelerator: GPU` (T4 is fine; A100/L4 if offered).
Then `Runtime → Run all`. Expected wall time for a full pass: ~45–90 min depending on GPU/CPU.

What runs, in order:
1. **gt-cache** (~5 min) — cache official PoseNet/SegNet outputs on the GT video.
2. **sweep** (~15 min) — AV1 encode grid, scored exactly like the official evaluator.
3. **sidechannel** (~10 min) — per-frame PoseNet correction (gradient affine + integer shift search), quantized.
4. **roi + sidechannel** (~15 min) — SegNet-ROI re-encode, then side-channel again.
5. **package + official evaluate (CPU)** (~10 min) — assemble `submissions/zhax_av1_sidechannel/` and verify with the repo's own `evaluate.sh`.

All artifacts (candidates, side-channels, `results.jsonl`, reports) are saved under `WORK_DIR`
(Google Drive `MyDrive/comma_challenge_work` if the mount succeeds, else local `/content/comma_work` —
download from the Files panel before the VM is reclaimed). Each stage is resumable: re-running a cell
skips finished work where possible.
"""),
    md("## 1. Clone repo (fork branch `colab-work`) + LFS assets (video + judge models)"),
    code("""!apt-get update -qq && apt-get install -y -qq git-lfs >/dev/null 2>&1
!git clone --depth 1 --branch colab-work https://github.com/zhaxal/comma_video_compression_challenge.git /content/comma_challenge || true
%cd /content/comma_challenge
!git lfs install && git lfs pull
!ls -lh videos/0.mkv models/
"""),
    md("## 2. Python deps + ffmpeg with libsvtav1 (falls back to a static build)"),
    code("""!pip install -q timm segmentation-models-pytorch einops av safetensors brotli pillow tqdm
import torch
print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
"""),
    code("""import subprocess, os
r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
if "libsvtav1" not in r.stdout:
    print("system ffmpeg lacks libsvtav1 — downloading static build")
    os.makedirs("/content/comma_challenge/work_out", exist_ok=True)
    subprocess.run("cd /tmp && curl -sL https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o ff.tar.xz "
                   "&& tar -xf ff.tar.xz && cp ffmpeg-*-amd64-static/ffmpeg /content/comma_challenge/work_out/ffmpeg", shell=True, check=True)
    r = subprocess.run(["/content/comma_challenge/work_out/ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
print("libsvtav1 available:", "libsvtav1" in r.stdout)
"""),
    md("## 3. Work directory — Google Drive if mount succeeds, else local VM disk"),
    code("""import os
WORK_DIR = "/content/comma_work"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK_DIR = "/content/drive/MyDrive/comma_challenge_work"
    print("Drive mounted")
except Exception as e:
    print("Drive mount failed, using local work dir:", e)
os.makedirs(WORK_DIR + "/candidates", exist_ok=True)
print("work dir:", WORK_DIR)
"""),
    md("## 4. Stage: GT cache — official PoseNet/SegNet outputs on the original video"),
    code("""import subprocess
subprocess.run(["python", "colab/pipeline.py", "gt-cache", "--work-dir", WORK_DIR], check=True)
"""),
    md("## 5. Stage: AV1 sweep — encode grid + exact scoring (baseline_fast ≈ 4.4 for reference)"),
    code("""subprocess.run(["python", "colab/pipeline.py", "sweep", "--work-dir", WORK_DIR], check=True)
"""),
    md("## 6. Stage: PoseNet side-channel on the best sweep candidate (affine optimization + shift search, quantized)"),
    code("""subprocess.run(["python", "colab/pipeline.py", "sidechannel", "--work-dir", WORK_DIR], check=True)
"""),
    md("""## 7. Stage: SegNet-ROI re-encode (best sweep params) + its side-channel

Outside the ROI (SegNet-uncertain / boundary pixels, dilated) frames are blurred before AV1 encoding,
so bits concentrate where SegNet is sensitive."""),
    code("""import json
best = None
for line in open(WORK_DIR + "/results.jsonl"):
    r = json.loads(line)
    if r.get("stage") == "sweep" and (best is None or r["score"] < best["score"]):
        best = r
print("base candidate:", best["tag"], best["score"])
subprocess.run(["python", "colab/pipeline.py", "roi", "--work-dir", WORK_DIR,
                "--tag", best["tag"], "--width", str(best["w"]), "--height", str(best["h"]),
                "--crf", str(best["crf"]), "--preset", str(best["preset"]), "--grain", str(best["grain"])], check=True)
subprocess.run(["python", "colab/pipeline.py", "sidechannel", "--work-dir", WORK_DIR,
                "--mkv", f"{WORK_DIR}/candidates/roi_{best['tag']}.mkv", "--tag", f"roi_{best['tag']}"], check=True)
"""),
    md("## 8. Package the best side-channel candidate into a submission + verify with the official evaluator (CPU)"),
    code("""best = None
for line in open(WORK_DIR + "/results.jsonl"):
    r = json.loads(line)
    if r.get("stage") == "sidechannel" and (best is None or r["score"] < best["score"]):
        best = r
print("packaging:", best["tag"], "in-memory score:", best["score"])
subprocess.run(["python", "colab/pipeline.py", "package", "--work-dir", WORK_DIR,
                "--name", "zhax_av1_sidechannel",
                "--mkv", best["mkv"], "--sidechannel", best["sidechannel"]], check=True)
"""),
    code("""subprocess.run(["bash", "evaluate.sh", "--submission-dir", "./submissions/zhax_av1_sidechannel",
                "--device", "cpu"], check=True)
print(open("submissions/zhax_av1_sidechannel/report.txt").read())
"""),
    md("""## 9. Collect results

Copy from `WORK_DIR` (Drive `MyDrive/comma_challenge_work`, or local `/content/comma_work` via the Files panel) and the repo dir:
- `results.jsonl` — every candidate's pose/seg/rate/score
- `submissions/zhax_av1_sidechannel/report.txt` — official evaluator output
- `submissions/zhax_av1_sidechannel/archive.zip` — the actual submission archive (upload/host for the PR link)

Paste the final report back into our chat and we'll review the numbers and decide next optimizations."""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}
OUT.write_text(json.dumps(nb, indent=1))
print("wrote", OUT, "cells:", len(cells))
