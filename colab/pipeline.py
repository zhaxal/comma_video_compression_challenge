#!/usr/bin/env python
"""Experimental pipeline for the comma video compression challenge.

Stages (each writes artifacts + JSON lines to --work-dir, resumable):

  gt-cache     Decode the GT video once; cache PoseNet outputs (600x6),
               SegNet argmax maps (600x384x512) and SegNet top-2 margins.
               These are exactly the quantities the official evaluator compares.
  sweep        Encode a grid of AV1 candidates, score each with the official
               distortion math (in memory), log results.jsonl.
  sidechannel  Per-frame PoseNet correction: optimize a per-frame affine
               color transform (gain/bias per channel, 6 numbers/frame) by
               backprop through the frozen PoseNet, then grid-search small
               integer shifts per frame. Params are quantized to int16/int8
               and re-scored exactly as the submission inflate will apply them.
  roi          Re-encode with SegNet-boundary/uncertainty ROI preprocessing:
               outside the ROI frames are blurred so AV1 spends its bits
               where SegNet/PoseNet are sensitive. Then re-run sidechannel.
  score        Score one .mkv (+ optional sidechannel.npz) exactly.
  package      Assemble submissions/<name>/ (inflate.py/sh, compress.sh,
               archive.zip) from the best candidate + sidechannel.

Inflate transform (shared by scorer and submission inflate.py, keep in sync):
  stored frame -> integer shift (stored-res px, edge pad) -> per-channel
  affine gain/bias -> bicubic upscale to 1164x874 -> binomial unsharp 0.27
  -> clamp/round uint8.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frame_utils import AVVideoDataset, yuv420_to_rgb, camera_size  # noqa: E402
from modules import DistortionNet, segnet_sd_path, posenet_sd_path  # noqa: E402

TARGET_W, TARGET_H = camera_size  # 1164, 874
SEG_W, SEG_H = 512, 384  # judge input size (segnet_model_input_size)
UNSHARP_DEFAULT = 0.27
_row = torch.tensor([1., 8., 28., 56., 70., 56., 28., 8., 1.])


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_nets(device):
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def original_size():
    return sum(f.stat().st_size for f in (ROOT / "videos").rglob("*") if f.is_file())


def log_result(work_dir: Path, rec: dict):
    work_dir.mkdir(parents=True, exist_ok=True)
    with open(work_dir / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT", json.dumps(rec), flush=True)


# ---------------------------------------------------------------- GT cache
def stage_gt_cache(work_dir: Path, device, batch=32):
    out = work_dir / "gt"
    if (out / "pose_out.npy").exists():
        print("gt cache exists, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    net = load_nets(device)
    # repo's AVVideoDataset asserts non-cuda; decode on CPU, infer on GPU
    ds = AVVideoDataset(["0.mkv"], data_dir=ROOT / "videos", batch_size=batch,
                        device=torch.device("cpu"))
    poses, segs, margins = [], [], []
    with torch.inference_mode():
        for _, _, b in ds:  # (B,2,874,1164,3) uint8
            x = b.float().to(device)
            pose_in, seg_in = net.preprocess_input(x)
            poses.append(net.posenet(pose_in)["pose"][..., :6].cpu().numpy())
            logits = net.segnet(seg_in.float())
            segs.append(logits.argmax(1).to(torch.uint8).cpu().numpy())
            top2 = logits.topk(2, dim=1).values
            margins.append((top2[:, 0] - top2[:, 1]).half().cpu().numpy())
            print(f"  gt batch {len(poses)}", flush=True)
    np.save(out / "pose_out.npy", np.concatenate(poses))
    np.save(out / "seg_argmax.npy", np.concatenate(segs))
    np.save(out / "seg_margin.npy", np.concatenate(margins))
    print("gt cache saved:", np.concatenate(poses).shape, np.concatenate(segs).shape)


def load_gt(work_dir: Path):
    g = work_dir / "gt"
    return {
        "pose": np.load(g / "pose_out.npy"),
        "seg": np.load(g / "seg_argmax.npy", mmap_mode="r"),
    }


def load_margin(work_dir: Path):
    return np.load(work_dir / "gt" / "seg_margin.npy", mmap_mode="r")


# ---------------------------------------------------------------- decoding
def decode_rgb_frames(path):
    """Yield uint8 HWC tensors for every frame, same conversion as evaluator."""
    import av
    fmt = "hevc" if str(path).endswith(".hevc") else None
    container = av.open(str(path), format=fmt)
    stream = container.streams.video[0]
    for frame in container.decode(stream):
        yield yuv420_to_rgb(frame)
    container.close()


def stored_hw(path):
    import av
    c = av.open(str(path))
    s = c.streams.video[0]
    hw = (s.height, s.width)
    c.close()
    return hw


# ---------------------------------------------------------------- inflate
def _unsharp_kernel(device, dtype):
    k = torch.outer(_row, _row) / (_row.sum() ** 2)
    return k.to(device=device, dtype=dtype).expand(3, 1, 9, 9).contiguous()


def apply_shift(x, dx, dy):
    """x: (N,C,H,W) float. Integer shift per frame is handled by caller loop
    grouping; here dx,dy are scalars for the whole batch (edge-replicate pad)."""
    if dx == 0 and dy == 0:
        return x
    h, w = x.shape[-2:]
    xp = F.pad(x, (abs(dx), abs(dx), abs(dy), abs(dy)), mode="replicate")
    sx = abs(dx) + dx
    sy = abs(dy) + dy
    return xp[..., sy:sy + h, sx:sx + w]


def inflate_batch(frames_u8, device, unsharp=UNSHARP_DEFAULT, gain=None, bias=None, shifts=None, frame_idx0=0):
    """frames_u8: (N,H,W,3) uint8 torch CPU. Returns (N,874,1164,3) uint8 on device.

    gain/bias: optional float arrays (N,3) for these frames (already sliced).
    shifts: optional int array (N,2) of (dx,dy) stored-res pixels.
    """
    x = frames_u8.float().to(device).permute(0, 3, 1, 2)  # device later
    if shifts is not None:
        sh = np.asarray(shifts, dtype=np.float32)
        dx = torch.as_tensor(sh[:, 0], device=device, dtype=x.dtype)
        dy = torch.as_tensor(sh[:, 1], device=device, dtype=x.dtype)
        x = _subpixel_shift(x, dx, dy)
    if gain is not None:
        g = torch.as_tensor(gain, device=device, dtype=x.dtype).view(-1, 3, 1, 1)
        b = torch.as_tensor(bias, device=device, dtype=x.dtype).view(-1, 3, 1, 1)
        x = x * g + b
    x = F.interpolate(x, size=(TARGET_H, TARGET_W), mode="bicubic", align_corners=False)
    if unsharp:
        blurred = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), _unsharp_kernel(device, x.dtype), groups=3)
        x = x + unsharp * (x - blurred)
    return x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1)


def _group_shifts(shifts):
    groups = {}
    for i, (dx, dy) in enumerate(shifts):
        groups.setdefault((int(dx), int(dy)), []).append(i)
    return [(k, torch.tensor(v)) for k, v in groups.items()]


# ---------------------------------------------------------------- scoring
def score_pairs(net, gt, pair_batches, device):
    """pair_batches: iterable of ((B,2,874,1164,3) uint8 device tensor, start_idx).
    Returns (pose_mse_mean, seg_dist_mean) over samples."""
    pose_sum, seg_sum, n = 0.0, 0.0, 0
    with torch.inference_mode():
        for batch, start in pair_batches:
            x = batch.float()
            pose_in, seg_in = net.preprocess_input(x)
            pose = net.posenet(pose_in)["pose"][..., :6]
            seg_logits = net.segnet(seg_in.float())
            bsz = batch.shape[0]
            gt_pose = torch.as_tensor(gt["pose"][start:start + bsz], device=device)
            pose_sum += (pose - gt_pose).pow(2).mean(dim=1).sum().item()
            gt_seg = torch.as_tensor(np.asarray(gt["seg"][start:start + bsz]), device=device)
            seg_sum += (seg_logits.argmax(1) != gt_seg).float().mean(dim=(1, 2)).sum().item()
            n += bsz
    return pose_sum / n, seg_sum / n


def iter_pair_batches_from_mkv(mkv, device, unsharp=UNSHARP_DEFAULT, side=None, batch_pairs=16):
    """Decode a stored mkv, inflate in memory, yield ((B,2,H,W,3) on device, start_pair)."""
    frames = []
    idx = 0

    def flush(frames, idx0):
        if not frames:
            return None
        t = torch.stack(frames)  # (N,H,W,3) uint8 cpu
        gain = bias = shifts = None
        if side is not None:
            gain = side["gain"][idx0:idx0 + len(frames)]
            bias = side["bias"][idx0:idx0 + len(frames)]
            shifts = side["shifts"][idx0:idx0 + len(frames)]
            # pad side arrays if the final frame was duplicated for pairing
            for arr_name in ("gain", "bias", "shifts"):
                arr = {"gain": gain, "bias": bias, "shifts": shifts}[arr_name]
                if len(arr) < len(frames):
                    arr = np.concatenate([arr, np.repeat(arr[-1:], len(frames) - len(arr), axis=0)])
                    if arr_name == "gain":
                        gain = arr
                    elif arr_name == "bias":
                        bias = arr
                    else:
                        shifts = arr
        full = inflate_batch(t, device, unsharp=unsharp, gain=gain, bias=bias, shifts=shifts)
        pairs = full.view(-1, 2, TARGET_H, TARGET_W, 3)
        return pairs.contiguous(), idx0 // 2

    for f in decode_rgb_frames(mkv):
        frames.append(f)
        idx += 1
        if len(frames) == batch_pairs * 2:
            yield flush(frames, idx - len(frames))
            frames = []
    if frames:
        start = idx - len(frames)
        while len(frames) % 2:  # odd tail: duplicate last frame to complete a pair
            frames.append(frames[-1])
        yield flush(frames, start)


def load_sidechannel(npz_path=None):
    if npz_path is None:
        return None
    d = np.load(npz_path)
    if "dx_q" in d.files:
        # 3 B/frame: dx,dy int8 at 1/8 px; luma bias int8 at 1/4 unit
        dx = d["dx_q"].astype(np.float32) / 8.0
        dy = d["dy_q"].astype(np.float32) / 8.0
        bias = np.repeat((d["b_q"].astype(np.float32) / 4.0)[:, None], 3, axis=1)
        out = {"gain": np.ones_like(bias), "bias": bias,
               "shifts": np.stack([dx, dy], 1).astype(np.float32)}
    else:
        out = {
            "gain": d["gain_q"].astype(np.float32) / 512.0,
            "bias": d["bias_q"].astype(np.float32),
            "shifts": d["shifts"].astype(np.float32),
        }
    if "unsharp" in d.files:
        out["unsharp"] = float(d["unsharp"])
    return out


def score_mkv(net, gt, mkv, device, unsharp=UNSHARP_DEFAULT, side=None, orig_bytes=None):
    t0 = time.time()
    if side is not None and "unsharp" in side:
        unsharp = side["unsharp"]
    pairs = iter_pair_batches_from_mkv(mkv, device, unsharp=unsharp, side=side)
    pose_mse, seg_dist = score_pairs(net, gt, pairs, device)
    size = Path(mkv).stat().st_size
    if side is not None:
        size += Path(side["_path"]).stat().st_size if "_path" in side else 0
    rate = size / (orig_bytes or original_size())
    score = 100 * seg_dist + math.sqrt(10 * pose_mse) + 25 * rate
    return {"pose_mse": pose_mse, "seg_dist": seg_dist, "size_bytes": size,
            "rate": rate, "score": score, "score_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- encoding
def ffmpeg_bin(work_dir=None):
    import shutil
    for cand in [str(work_dir / "ffmpeg") if work_dir else None, shutil.which("ffmpeg")]:
        if cand and Path(cand).exists():
            r = subprocess.run([cand, "-hide_banner", "-encoders"], capture_output=True, text=True)
            if "libsvtav1" in r.stdout:
                return cand
    raise RuntimeError("ffmpeg with libsvtav1 not found; see notebook setup cell")


def encode_av1_file(ffmpeg, inp, out, w, h, crf, preset, grain, keyint=300):
    cmd = [ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-r", "20", "-fflags", "+genpts", "-i", str(inp),
           "-vf", f"scale={w}:{h}:flags=lanczos",
           "-pix_fmt", "yuv420p", "-c:v", "libsvtav1", "-preset", str(preset), "-crf", str(crf),
           "-svtav1-params", f"film-grain={grain}:keyint={keyint}:scd=0",
           "-r", "20", str(out)]
    subprocess.run(cmd, check=True)


def encode_av1_pipe(ffmpeg, frame_iter, w, h, out, crf, preset, grain, keyint=300):
    cmd = [ffmpeg, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "20", "-i", "-",
           "-pix_fmt", "yuv420p", "-c:v", "libsvtav1", "-preset", str(preset), "-crf", str(crf),
           "-svtav1-params", f"film-grain={grain}:keyint={keyint}:scd=0",
           "-f", "matroska", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in frame_iter:  # uint8 NHWC tensor or ndarray (h,w,3)
            arr = f.numpy() if torch.is_tensor(f) else np.asarray(f)
            p.stdin.write(arr.tobytes())
    finally:
        p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg pipe encode failed")


# ---------------------------------------------------------------- sweep
SWEEP_DEFAULT = [
    # tag,        width, height, crf, preset, grain
    ("s524_c26_p2_g10", 524, 394, 26, 2, 10),
    ("s524_c31_p1_g22", 524, 394, 31, 1, 22),
    ("s524_c36_p1_g10", 524, 394, 36, 1, 10),
    ("s524_c42_p1_g10", 524, 394, 42, 1, 10),
    ("s512_c31_p1_g10", 512, 384, 31, 1, 10),
    ("s448_c28_p1_g10", 448, 336, 28, 1, 10),
]


def stage_sweep(work_dir: Path, device, candidates=SWEEP_DEFAULT):
    ffmpeg = ffmpeg_bin(work_dir)
    net = load_nets(device)
    gt = load_gt(work_dir)
    cand_dir = work_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for tag, w, h, crf, preset, grain in candidates:
        out = cand_dir / f"{tag}.mkv"
        rec = {"tag": tag, "w": w, "h": h, "crf": crf, "preset": preset, "grain": grain}
        if not out.exists():
            t0 = time.time()
            encode_av1_file(ffmpeg, ROOT / "videos" / "0.mkv", out, w, h, crf, preset, grain)
            rec["encode_s"] = round(time.time() - t0, 1)
        rec.update(score_mkv(net, gt, out, device))
        rec["mkv"] = str(out)
        log_result(work_dir, {"stage": "sweep", **rec})


def best_candidate(work_dir: Path):
    best = None
    for line in (work_dir / "results.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("stage") in ("sweep", "roi") and (best is None or r["score"] < best["score"]):
            best = r
    return best


# ------------------------------------------------------- pose sidechannel
def _frames_array(mkv):
    frames = [f.numpy() for f in decode_rgb_frames(mkv)]
    return np.stack(frames)  # (N,h,w,3) uint8


def _rgb_to_yuv6_grad(rgb_chw):
    """Differentiable copy of frame_utils.rgb_to_yuv6 (the official one is
    @torch.no_grad(), which silently detaches the sidechannel gradient graph).
    Same math: full-range Y, BT.601 limited U/V, 2x2 subsample, y00/y10/y01/y11."""
    H, W = rgb_chw.shape[-2], rgb_chw.shape[-1]
    rgb = rgb_chw[..., :, :2 * (H // 2), :2 * (W // 2)]
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    Y = (R * 0.299 + G * 0.587 + B * 0.114).clamp(0.0, 255.0)
    U = ((B - Y) / 1.772 + 128.0).clamp(0.0, 255.0)
    V = ((R - Y) / 1.402 + 128.0).clamp(0.0, 255.0)
    U_sub = (U[..., 0::2, 0::2] + U[..., 1::2, 0::2] +
             U[..., 0::2, 1::2] + U[..., 1::2, 1::2]) * 0.25
    V_sub = (V[..., 0::2, 0::2] + V[..., 1::2, 0::2] +
             V[..., 0::2, 1::2] + V[..., 1::2, 1::2]) * 0.25
    return torch.stack([Y[..., 0::2, 0::2], Y[..., 1::2, 0::2],
                        Y[..., 0::2, 1::2], Y[..., 1::2, 1::2], U_sub, V_sub], dim=-3)


def _pose_preprocess_grad(x):
    """x: (b,2,3,H,W) -> (b,12,384,512) matching PoseNet.preprocess_input."""
    b, t, c, h, w = x.shape
    y = F.interpolate(x.reshape(b * t, c, h, w), size=(SEG_H, SEG_W), mode="bilinear")
    y = _rgb_to_yuv6_grad(y)
    return y.reshape(b, t * y.shape[1], y.shape[-2], y.shape[-1])


def _pose_forward(net, frames_u8_nhwc_device_float, idx_pairs, gt_pose, device):
    """frames: (2B,3,h,w) float already affine/shift applied. Returns pose MSE."""
    x = F.interpolate(frames_u8_nhwc_device_float, size=(TARGET_H, TARGET_W),
                      mode="bicubic", align_corners=False)
    b = len(idx_pairs)
    x = x.view(b, 2, 3, TARGET_H, TARGET_W)
    pose = net.posenet(_pose_preprocess_grad(x))["pose"][..., :6]
    gt = torch.as_tensor(gt_pose[idx_pairs], device=device)
    return (pose - gt).pow(2).mean()


def _subpixel_shift(x, dx, dy, pad=8):
    """x: (N,C,H,W) float; per-frame sub-pixel shift (dx,dy) in stored px,
    matching apply_shift's convention: out[x] = in[x + dx], out[y] = in[y + dy].

    Implemented as replicate-pad + grid_sample(zeros) + crop so it runs on
    MPS too (which lacks grid_sample's border padding mode).
    """
    n, c, h, w = x.shape
    if not (dx.requires_grad or dy.requires_grad) and \
            float(dx.detach().abs().max()) < 1e-6 and float(dy.detach().abs().max()) < 1e-6:
        return x
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    hp, wp = h + 2 * pad, w + 2 * pad
    ys = torch.linspace(-1, 1, hp, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1, 1, wp, device=x.device, dtype=x.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1,hp,wp,2)
    off = torch.stack([dx * (2.0 / max(wp - 1, 1)), dy * (2.0 / max(hp - 1, 1))], -1)
    grid = base + off.view(n, 1, 1, 2)
    out = F.grid_sample(xp, grid, mode="bilinear", padding_mode="zeros",
                        align_corners=True)
    return out[..., pad:pad + h, pad:pad + w]


def _pose_batch(net, x_nchw, idx_pairs, gt_pose, device, unsharp=UNSHARP_DEFAULT):
    """Per-pair PoseNet MSE for 2B stored-res frames already transformed.

    Mirrors the real inflate path: bicubic upscale to camera_size followed by
    the same binomial unsharp, so parameters tuned here transfer to scoring.
    """
    b = len(idx_pairs)
    x = F.interpolate(x_nchw, size=(TARGET_H, TARGET_W), mode="bicubic",
                      align_corners=False)
    if unsharp:
        blurred = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"),
                           _unsharp_kernel(device, x.dtype), groups=3)
        x = x + unsharp * (x - blurred)
    x = x.clamp(0, 255)  # inflate_batch clamps uint8 output; match it
    x = x + (x.round() - x).detach()  # straight-through uint8 rounding
    x = x.view(b, 2, 3, TARGET_H, TARGET_W)
    pose = net.posenet(_pose_preprocess_grad(x))["pose"][..., :6]
    gt = torch.as_tensor(gt_pose[idx_pairs], device=device)
    return (pose - gt).pow(2)


def optimize_side_subpixel(net, frames_np, gt_pose, device, epochs=24, batch_pairs=8,
                           lr_shift=0.04, lr_bias=0.2, lim=8.0, bias_lim=24.0,
                           init=None, log_every=4, unsharp=UNSHARP_DEFAULT):
    """Fit per-frame (dx,dy,bias) by backprop through the frozen PoseNet.

    PoseNet emits 6 numbers per pair; two frames x (dx,dy,bias) = 6 free
    parameters, exactly enough to fit the target pose vector. A luma bias is the
    only photometric term so SegNet stays unharmed (no per-channel gain).
    """
    n = len(frames_np)

    def leaf(v):
        return torch.tensor(np.asarray(v, dtype=np.float32), device=device,
                            requires_grad=True)

    dx = leaf(init["dx"]) if init else leaf(np.zeros(n))
    dy = leaf(init["dy"]) if init else leaf(np.zeros(n))
    b = leaf(init["b"]) if init else leaf(np.zeros(n))
    opt = torch.optim.Adam([
        {"params": [dx], "lr": lr_shift},
        {"params": [dy], "lr": lr_shift},
        {"params": [b], "lr": lr_bias},
    ])
    frames_t = torch.from_numpy(frames_np)
    pairs = np.arange(n // 2)
    base_lrs = [g["lr"] for g in opt.param_groups]
    for ep in range(epochs):
        frac = ep / max(epochs - 1, 1)
        lr_mul = 1.0 if frac < 0.55 else (0.3 if frac < 0.85 else 0.1)
        for g, bl in zip(opt.param_groups, base_lrs):
            g["lr"] = bl * lr_mul
        tot, cnt = 0.0, 0
        for s in range(0, len(pairs), batch_pairs):
            pidx = pairs[s:s + batch_pairs]
            ids = np.stack([pidx * 2, pidx * 2 + 1], 1).reshape(-1)
            x = frames_t[ids].float().to(device).permute(0, 3, 1, 2)
            x = _subpixel_shift(x, dx[ids], dy[ids])
            x = x + b[ids].view(-1, 1, 1, 1)
            loss = _pose_batch(net, x, pidx, gt_pose, device, unsharp=unsharp).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dx.clamp_(-lim, lim)
                dy.clamp_(-lim, lim)
                b.clamp_(-bias_lim, bias_lim)
            tot += loss.item() * len(pidx)
            cnt += len(pidx)
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  subpixel epoch {ep}: pose_mse={tot / cnt:.6f}", flush=True)
    return dx.detach().cpu().numpy(), dy.detach().cpu().numpy(), b.detach().cpu().numpy()


def polish_side_int(net, frames_np, gt_pose, device, dx, dy, b, radius=1,
                    bias_delta=2.0, rounds=2, batch_pairs=8, unsharp=UNSHARP_DEFAULT):
    """Greedy integer coordinate descent around the rounded sub-pixel solution,
    evaluated on the stored-res pair pose loss (fast, inference mode)."""
    n = len(frames_np)
    shifts = np.stack([np.round(dx), np.round(dy)], 1).astype(np.int64)
    biases = np.round(np.asarray(b)).astype(np.float32)
    frames_t = torch.from_numpy(frames_np)
    pairs = np.arange(n // 2)
    deltas = [(ddx, ddy) for ddy in range(-radius, radius + 1)
              for ddx in range(-radius, radius + 1)]

    def build(ids):
        base = frames_t[ids].float().to(device).permute(0, 3, 1, 2)
        out = torch.empty_like(base)
        for (sdx, sdy), ixs in _group_shifts(shifts[ids]):
            out[ixs] = apply_shift(base[ixs], int(sdx), int(sdy))
        return out + torch.as_tensor(biases[ids], device=device).view(-1, 1, 1, 1)

    with torch.inference_mode():
        for rnd in range(rounds):
            for s in range(0, len(pairs), batch_pairs):
                pidx = pairs[s:s + batch_pairs]
                ids = np.stack([pidx * 2, pidx * 2 + 1], 1).reshape(-1)
                shifted = build(ids)
                # --- integer shift refinement (delta relative to current)
                for slot in range(2):
                    rows = torch.arange(slot, len(ids), 2)
                    fidx = pidx * 2 + slot
                    best_m = np.full(len(pidx), np.inf, dtype=np.float32)
                    best_d = np.zeros((len(pidx), 2), dtype=np.int64)
                    for (ddx, ddy) in deltas:
                        xc = shifted.clone()
                        xc[rows] = apply_shift(shifted[rows], ddx, ddy)
                        m = _pose_batch(net, xc, pidx, gt_pose, device, unsharp=unsharp).mean(1).cpu().numpy()
                        upd = m < best_m
                        best_m[upd] = m[upd]
                        best_d[upd] = (ddx, ddy)
                    shifts[fidx] += best_d
                    # apply the per-frame winning delta onto `shifted`
                    xc = shifted.clone()
                    for (ddx, ddy), ixs in _group_shifts(best_d):
                        xc[rows[ixs]] = apply_shift(shifted[rows[ixs]], int(ddx), int(ddy))
                    shifted = xc
                # --- luma bias refinement
                for slot in range(2):
                    rows = torch.arange(slot, len(ids), 2)
                    fidx = pidx * 2 + slot
                    best_m = np.full(len(pidx), np.inf, dtype=np.float32)
                    best_db = np.zeros(len(pidx), dtype=np.float32)
                    for db in (-bias_delta, 0.0, bias_delta):
                        xc = shifted.clone()
                        xc[rows] = xc[rows] + db
                        m = _pose_batch(net, xc, pidx, gt_pose, device, unsharp=unsharp).mean(1).cpu().numpy()
                        upd = m < best_m
                        best_m[upd] = m[upd]
                        best_db[upd] = db
                    biases[fidx] += best_db
                    shifted[rows] = shifted[rows] + torch.as_tensor(
                        best_db, device=device, dtype=shifted.dtype).view(-1, 1, 1, 1)
            print(f"  polish round {rnd} done", flush=True)
    return shifts[:, 0].astype(np.float32), shifts[:, 1].astype(np.float32), biases


def optimize_affine(net, frames_np, gt_pose, device, epochs=3, batch_pairs=16,
                    init_gain=None, init_bias=None, fixed_shifts=None):
    n = len(frames_np)
    gain = torch.ones(n, 3, device=device, requires_grad=True) if init_gain is None \
        else torch.as_tensor(init_gain, device=device, dtype=torch.float32).clone().requires_grad_(True)
    bias = torch.zeros(n, 3, device=device, requires_grad=True) if init_bias is None \
        else torch.as_tensor(init_bias, device=device, dtype=torch.float32).clone().requires_grad_(True)
    opt = torch.optim.Adam([
        {"params": [gain], "lr": 0.004},
        {"params": [bias], "lr": 0.8},
    ])
    frames_t = torch.from_numpy(frames_np)
    pair_idx = np.arange(n // 2)
    for ep in range(epochs):
        tot, cnt = 0.0, 0
        for s in range(0, len(pair_idx), batch_pairs):
            idx = pair_idx[s:s + batch_pairs]
            fidx = np.stack([idx * 2, idx * 2 + 1], 1).reshape(-1)
            x = frames_t[fidx].float().to(device).permute(0, 3, 1, 2)
            if fixed_shifts is not None:
                sh = fixed_shifts[fidx]
                out = torch.empty_like(x)
                for (dx, dy), ixs in _group_shifts(sh):
                    out[ixs] = apply_shift(x[ixs], int(dx), int(dy))
                x = out
            x = x * gain[fidx].view(-1, 3, 1, 1) + bias[fidx].view(-1, 3, 1, 1)
            loss = _pose_forward(net, x, idx, gt_pose, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                gain.clamp_(0.75, 1.30)
                bias.clamp_(-40, 40)
            tot += loss.item() * len(idx)
            cnt += len(idx)
        print(f"  affine epoch {ep}: pose_mse={tot / cnt:.6f}", flush=True)
    return gain.detach().cpu().numpy(), bias.detach().cpu().numpy()


def search_shifts(net, frames_np, gt_pose, device, gain, bias, lim=1, batch_pairs=32):
    """Grid-search integer (dx,dy) in [-lim,lim]^2 stored-res px per frame,
    minimizing PoseNet MSE of its pair. One coordinate pass over both frame
    slots (partner held at current best). lim=1 -> 9 combos; stored px is
    ~1px at the evaluators' 512px width for the 0.45-scale candidates."""
    n = len(frames_np)
    shifts = np.zeros((n, 2), dtype=np.int64)
    frames_t = torch.from_numpy(frames_np)
    combos = [(dx, dy) for dy in range(-lim, lim + 1) for dx in range(-lim, lim + 1)]

    def pose_mse_for(frame_ids, cand_shifts):
        x = frames_t[frame_ids].float().to(device).permute(0, 3, 1, 2)
        out = torch.empty_like(x)
        for (dx, dy), ixs in _group_shifts(np.array(cand_shifts)):
            out[ixs] = apply_shift(x[ixs], int(dx), int(dy))
        g = torch.as_tensor(gain[frame_ids], device=device).view(-1, 3, 1, 1)
        b = torch.as_tensor(bias[frame_ids], device=device).view(-1, 3, 1, 1)
        x = out * g + b
        return x

    with torch.inference_mode():
        for pass_i in range(1):
            pairs = np.arange(n // 2)
            for s in range(0, len(pairs), batch_pairs):
                pidx = pairs[s:s + batch_pairs]
                for slot in range(2):
                    fidx = pidx * 2 + slot
                    partner = pidx * 2 + (1 - slot)
                    best_mse = np.full(len(pidx), np.inf)
                    best_combo = [tuple(shifts[f]) for f in fidx]
                    for (dx, dy) in combos:
                        cand = shifts.copy()
                        cand[fidx] = (dx, dy)
                        ids = np.stack([pidx * 2, pidx * 2 + 1], 1).reshape(-1)
                        x = pose_mse_for(ids, cand[ids])
                        # pose mse per pair
                        xx = F.interpolate(x, size=(TARGET_H, TARGET_W), mode="bicubic", align_corners=False)
                        xx = xx.view(-1, 2, 3, TARGET_H, TARGET_W).permute(0, 1, 3, 4, 2).contiguous()
                        pose_in, _ = net.preprocess_input(xx)
                        pose = net.posenet(pose_in)["pose"][..., :6]
                        gt = torch.as_tensor(gt_pose[pidx], device=device)
                        mse = (pose - gt).pow(2).mean(dim=1).cpu().numpy()
                        upd = mse < best_mse
                        best_mse[upd] = mse[upd]
                        for j in np.where(upd)[0]:
                            best_combo[j] = (dx, dy)
                    for j, f in enumerate(fidx):
                        shifts[f] = best_combo[j]
            print(f"  shift search pass {pass_i} done", flush=True)
    return shifts


def stage_sidechannel(work_dir: Path, device, mkv_path, tag, epochs=24, do_shifts=True,
                      method="subpixel", polish=False,
                      unsharp_grid=(0.0, 0.18, 0.27, 0.36)):
    net = load_nets(device)
    gt = load_gt(work_dir)
    gt_pose = gt["pose"]
    frames_np = _frames_array(mkv_path)
    n = len(frames_np)
    print(f"decoded {frames_np.shape} frames from {mkv_path}")
    if method == "gain":
        gain, bias = optimize_affine(net, frames_np, gt_pose, device, epochs=max(epochs, 3))
        if do_shifts:
            shifts = search_shifts(net, frames_np, gt_pose, device, gain, bias)
        else:
            shifts = np.zeros((n, 2), np.int64)
        dx = shifts[:, 0].astype(np.float32)
        dy = shifts[:, 1].astype(np.float32)
        b = np.zeros(n, np.float32)

        def save_npz(us):
            np.savez_compressed(out_npz, gain_q=np.round(gain * 512).astype(np.int16),
                                bias_q=np.round(bias).astype(np.int16),
                                shifts=shifts.astype(np.int8), unsharp=np.float32(us))
    else:
        dx, dy, b = optimize_side_subpixel(net, frames_np, gt_pose, device, epochs=epochs)
        if polish:
            dx, dy, b = polish_side_int(net, frames_np, gt_pose, device, dx, dy, b)
        # 3 B/frame: int8 dx,dy at 1/8 px and int8 luma bias at 1/4 unit
        dx_q = np.clip(np.round(np.asarray(dx) * 8.0), -127, 127).astype(np.int8)
        dy_q = np.clip(np.round(np.asarray(dy) * 8.0), -127, 127).astype(np.int8)
        b_q = np.clip(np.round(np.asarray(b) * 4.0), -127, 127).astype(np.int8)

        def save_npz(us):
            np.savez_compressed(out_npz, dx_q=dx_q, dy_q=dy_q, b_q=b_q,
                                unsharp=np.float32(us))

    out_npz = work_dir / "candidates" / f"{tag}.sidechannel.npz"
    best = None
    for us in unsharp_grid:
        save_npz(us)
        side = load_sidechannel(out_npz)
        side["_path"] = str(out_npz)
        rec = {"stage": "sidechannel_try", "tag": tag, "mkv": str(mkv_path),
               "unsharp": us, "method": method}
        rec.update(score_mkv(net, gt, mkv_path, device, side=side))
        log_result(work_dir, rec)
        print(f"  unsharp {us:.2f}: score {rec['score']:.4f} "
              f"(pose {rec['pose_mse']:.5f} seg {rec['seg_dist']:.5f} "
              f"rate {rec['rate']:.5f})", flush=True)
        if best is None or rec["score"] < best[0]["score"]:
            best = (rec, us)
    rec, us = best
    save_npz(us)
    rec2 = {"stage": "sidechannel", "tag": tag, "mkv": str(mkv_path),
            "sidechannel": str(out_npz), "unsharp": us, "method": method}
    rec2.update({k: rec[k] for k in ("pose_mse", "seg_dist", "size_bytes", "rate", "score")})
    log_result(work_dir, rec2)
    print(f"  best sidechannel: score {rec2['score']:.4f} unsharp {us:.2f}", flush=True)
    return out_npz


# ------------------------------------------------------------------- ROI
def build_roi_weights(work_dir: Path, stored_hw, device, thr=2.0, dilate=21):
    seg = np.asarray(load_gt(work_dir)["seg"])          # (600,384,512)
    margin = np.asarray(load_margin(work_dir)).astype(np.float32)
    bnd = np.zeros_like(seg, dtype=bool)
    bnd[:, :, 1:] |= seg[:, :, 1:] != seg[:, :, :-1]
    bnd[:, 1:, :] |= seg[:, 1:, :] != seg[:, :-1, :]
    roi = (margin < thr) | bnd
    t = torch.from_numpy(roi.astype(np.float32)).unsqueeze(1).to(device)
    if dilate > 1:
        t = F.max_pool2d(t, kernel_size=dilate, stride=1, padding=dilate // 2)
    # feather: avg-pool blur
    t = F.avg_pool2d(F.pad(t, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)
    h, w = stored_hw
    t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1)
    weights = t[:, 0].cpu().numpy().astype(np.float16)  # (600,h,w)
    print(f"roi mean weight {weights.mean():.3f}  frac>0.5 {(weights > 0.5).mean():.3f}")
    return weights


def _blur2x(x):
    """Strong binomial blur for one (N,C,H,W) float batch (9-tap, twice)."""
    row = torch.tensor([1., 8., 28., 56., 70., 56., 28., 8., 1.], device=x.device, dtype=x.dtype)
    k = torch.outer(row, row) / (row.sum() ** 2)
    k = k.expand(x.shape[1], 1, 9, 9).contiguous()
    for _ in range(2):
        x = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), k, groups=x.shape[1])
    return x


def stage_roi(work_dir: Path, device, base_tag, w, h, crf, preset, grain, thr=2.0, outside_blur=0.85):
    ffmpeg = ffmpeg_bin(work_dir)
    roi = build_roi_weights(work_dir, (h, w), device, thr=thr)  # (600,h,w)
    tag = f"roi_{base_tag}"
    out = work_dir / "candidates" / f"{tag}.mkv"

    def preprocessed_frames():
        buf = []
        for f in decode_rgb_frames(ROOT / "videos" / "0.mkv"):
            buf.append(f)
            if len(buf) == 32:
                yield from _roi_flush(buf)
                buf = []
        if buf:
            yield from _roi_flush(buf)

    state = {"i": 0}

    def _roi_flush(buf):
        x = torch.stack(buf).float().to(device).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False)
        idx = np.arange(state["i"], state["i"] + len(buf))
        wts = torch.from_numpy(roi[idx // 2].astype(np.float32)).to(device).unsqueeze(1)
        blurred = _blur2x(x)
        outside = (1 - outside_blur) * x + outside_blur * blurred
        y = wts * x + (1 - wts) * outside
        state["i"] += len(buf)
        return [t.permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu() for t in y]

    encode_av1_pipe(ffmpeg, preprocessed_frames(), w, h, out, crf, preset, grain)
    net = load_nets(device)
    gt = load_gt(work_dir)
    rec = {"stage": "roi", "tag": tag, "w": w, "h": h, "crf": crf, "preset": preset, "grain": grain,
           "thr": thr, "outside_blur": outside_blur, "mkv": str(out)}
    rec.update(score_mkv(net, gt, out, device))
    log_result(work_dir, rec)
    return out


# ---------------------------------------------------------------- package
INFLATE_PY = '''#!/usr/bin/env python
"""Inflate: decode stored AV1 -> sub-pixel shift -> luma bias -> bicubic
upscale -> binomial unsharp -> raw uint8 RGB at 1164x874. Must match
colab/pipeline.py._subpixel_shift / inflate_batch exactly."""
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/submissions/", 1)[0])
from frame_utils import camera_size, yuv420_to_rgb  # noqa: E402

TARGET_W, TARGET_H = camera_size
_row = torch.tensor([1., 8., 28., 56., 70., 56., 28., 8., 1.])
KERNEL = (torch.outer(_row, _row) / (_row.sum() ** 2)).expand(3, 1, 9, 9).contiguous()
UNSHARP = 0.27
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      ("mps" if torch.backends.mps.is_available() else "cpu"))


def subpixel_shift(x, dx, dy, pad=8):
    """out[x] = in[x + dx] (bilinear), replicate-padded so borders match."""
    if float(dx.abs().max()) < 1e-6 and float(dy.abs().max()) < 1e-6:
        return x
    n, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    hp, wp = h + 2 * pad, w + 2 * pad
    ys = torch.linspace(-1, 1, hp, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1, 1, wp, device=x.device, dtype=x.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    off = torch.stack([dx * (2.0 / max(wp - 1, 1)),
                       dy * (2.0 / max(hp - 1, 1))], -1)
    grid = base + off.view(n, 1, 1, 2)
    out = F.grid_sample(xp, grid, mode="bilinear", padding_mode="zeros",
                        align_corners=True)
    return out[..., pad:pad + h, pad:pad + w]


def inflate_one(src, dst, side):
    import av
    container = av.open(src)
    stream = container.streams.video[0]
    count = 0
    buf = []
    strength = float(side["unsharp"]) if side is not None and "unsharp" in side else UNSHARP

    def flush(buf, start):
        x = torch.stack(buf).float().to(DEVICE).permute(0, 3, 1, 2)
        if side is not None:
            sh = np.asarray(side["shifts"][start:start + len(buf)], dtype=np.float32)
            dx = torch.as_tensor(sh[:, 0], device=DEVICE, dtype=x.dtype)
            dy = torch.as_tensor(sh[:, 1], device=DEVICE, dtype=x.dtype)
            x = subpixel_shift(x, dx, dy)
            g = torch.as_tensor(side["gain"][start:start + len(buf)], device=DEVICE).view(-1, 3, 1, 1)
            b = torch.as_tensor(side["bias"][start:start + len(buf)], device=DEVICE).view(-1, 3, 1, 1)
            x = x * g + b
        x = F.interpolate(x, size=(TARGET_H, TARGET_W), mode="bicubic", align_corners=False)
        blurred = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"),
                           KERNEL.to(DEVICE, x.dtype).contiguous(), groups=3)
        x = x + strength * (x - blurred)
        return x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    with open(dst, "wb") as fout:
        for frame in container.decode(stream):
            buf.append(yuv420_to_rgb(frame))
            count += 1
            if len(buf) == 32:
                fout.write(flush(buf, count - 32).tobytes())
                buf = []
        if buf:
            fout.write(flush(buf, count - len(buf)).tobytes())
    container.close()
    return count


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    side = None
    if len(sys.argv) > 3:
        d = np.load(sys.argv[3])
        if "dx_q" in d.files:
            dx = d["dx_q"].astype(np.float32) / 8.0
            dy = d["dy_q"].astype(np.float32) / 8.0
            bias = np.repeat((d["b_q"].astype(np.float32) / 4.0)[:, None], 3, axis=1)
            side = {"gain": np.ones_like(bias), "bias": bias,
                    "shifts": np.stack([dx, dy], 1).astype(np.float32)}
        else:
            side = {"gain": d["gain_q"].astype(np.float32) / 512.0,
                    "bias": d["bias_q"].astype(np.float32),
                    "shifts": d["shifts"].astype(np.float32)}
        if "unsharp" in d.files:
            side["unsharp"] = float(d["unsharp"])
    print(f"wrote {inflate_one(src, dst, side)} frames")
'''

INFLATE_SH = """#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SUB_NAME="$(basename "$HERE")"
DATA_DIR="$1"; OUTPUT_DIR="$2"; FILE_LIST="$3"
mkdir -p "$OUTPUT_DIR"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  BASE="${line%.*}"
  SRC="${DATA_DIR}/${BASE}.mkv"
  DST="${OUTPUT_DIR}/${BASE}.raw"
  [ ! -f "$SRC" ] && echo "ERROR: ${SRC} not found" >&2 && exit 1
  cd "$ROOT"
  python -m "submissions.${SUB_NAME}.inflate" "$SRC" "$DST" "${DATA_DIR}/sidechannel.npz"
done < "$FILE_LIST"
"""


def stage_package(work_dir: Path, name: str, mkv_path: Path, side_npz: Path = None, extra_rec=None):
    sub = ROOT / "submissions" / name
    sub.mkdir(parents=True, exist_ok=True)
    archive = sub / "archive"
    archive.mkdir(exist_ok=True)
    for f in archive.iterdir():
        f.unlink()
    import shutil
    shutil.copy(mkv_path, archive / "0.mkv")
    if side_npz:
        shutil.copy(side_npz, archive / "sidechannel.npz")
    (sub / "inflate.py").write_text(INFLATE_PY)
    (sub / "inflate.sh").write_text(INFLATE_SH)
    subprocess.run(["chmod", "+x", str(sub / "inflate.sh")], check=True)
    # zip stored (mkv is already compressed; zip -0 avoids size surprises)
    z = sub / "archive.zip"
    if z.exists():
        z.unlink()
    subprocess.run(["zip", "-0", "-j", str(z), *[str(p) for p in sorted(archive.iterdir())]],
                   check=True, capture_output=True)
    size = z.stat().st_size
    rec = {"stage": "package", "tag": name, "archive_zip": str(z), "archive_bytes": size,
           "rate": size / original_size()}
    if extra_rec:
        rec.update({k: extra_rec[k] for k in ("pose_mse", "seg_dist", "score") if k in extra_rec})
        rec["score_with_zip_size"] = 100 * rec.get("seg_dist", 0) + math.sqrt(10 * rec.get("pose_mse", 0)) + 25 * rec["rate"]
    # README + compress.sh (facts; author writes the final PR text themselves)
    lines = [f"# {name}", "",
             "AV1 (libsvtav1) base stream at reduced resolution plus a per-frame PoseNet",
             "side channel (3 bytes/frame: int8 dx,dy at 1/8 px + int8 luma bias at 1/4 unit)",
             "backprop through the frozen PoseNet at compression time and applied in inflate.",
             ""]
    if extra_rec:
        lines += [f"- pose_mse: {extra_rec.get('pose_mse')}",
                  f"- seg_dist: {extra_rec.get('seg_dist')}",
                  f"- archive.zip: {size} bytes (rate {rec['rate']:.6f})",
                  f"- score (in-memory scorer, zip size): {rec.get('score_with_zip_size'):.4f}",
                  "- verify: `bash evaluate.sh --submission-dir ./submissions/" + name + " --device cpu`", ""]
    lines += ["Reproduce compression with `colab/pipeline.py` stages "
              "(gt-cache -> sweep/roi -> sidechannel -> package).", ""]
    (sub / "README.md").write_text("\n".join(lines))
    (sub / "compress.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "# Compression is produced by the experiment pipeline in colab/pipeline.py:\n"
        "#   python colab/pipeline.py gt-cache --work-dir <work>\n"
        "#   python colab/pipeline.py sweep    --work-dir <work>\n"
        "#   python colab/pipeline.py roi      --work-dir <work> ...\n"
        "#   python colab/pipeline.py sidechannel --work-dir <work> --mkv <best.mkv>\n"
        "#   python colab/pipeline.py package  --work-dir <work> --name " + name + " --mkv <best.mkv> --sidechannel <best.sidechannel.npz>\n")
    subprocess.run(["chmod", "+x", str(sub / "compress.sh")], check=True)
    log_result(work_dir, rec)
    print(f"packaged {sub} archive.zip={size} bytes rate={rec['rate']:.6f}")
    print("next: uv run bash evaluate.sh --submission-dir "
          f"./submissions/{name} --device cpu   (or cuda only with DALI installed)")
    return sub


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gt-cache", "sweep", "sidechannel", "roi", "score", "package"])
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work_out")
    ap.add_argument("--device", default=None)
    ap.add_argument("--mkv", type=Path, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--name", default="zhax_av1_sidechannel")
    ap.add_argument("--sidechannel", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--method", choices=["subpixel", "gain"], default="subpixel")
    ap.add_argument("--polish", action="store_true")
    ap.add_argument("--no-shifts", action="store_true")
    ap.add_argument("--crf", type=int, default=31)
    ap.add_argument("--preset", type=int, default=1)
    ap.add_argument("--grain", type=int, default=10)
    ap.add_argument("--width", type=int, default=524)
    ap.add_argument("--height", type=int, default=394)
    ap.add_argument("--thr", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    print("device:", device, "work:", args.work_dir)
    if args.stage == "gt-cache":
        stage_gt_cache(args.work_dir, device, batch=args.batch)
    elif args.stage == "sweep":
        stage_sweep(args.work_dir, device)
    elif args.stage == "sidechannel":
        mkv = args.mkv
        tag = args.tag
        if mkv is None:
            best = best_candidate(args.work_dir)
            mkv, tag = Path(best["mkv"]), best["tag"]
        stage_sidechannel(args.work_dir, device, mkv, tag or mkv.stem,
                          epochs=args.epochs, do_shifts=not args.no_shifts,
                          method=args.method, polish=args.polish)
    elif args.stage == "roi":
        stage_roi(args.work_dir, device, base_tag=args.tag or "base",
                  w=args.width, h=args.height, crf=args.crf, preset=args.preset,
                  grain=args.grain, thr=args.thr)
    elif args.stage == "score":
        net = load_nets(device)
        gt = load_gt(args.work_dir)
        side = load_sidechannel(args.sidechannel)
        if side is not None and args.sidechannel:
            side["_path"] = str(args.sidechannel)
        print(score_mkv(net, gt, args.mkv, device, side=side))
    elif args.stage == "package":
        extra = None
        if args.mkv is not None:
            net = load_nets(device)
            gt = load_gt(args.work_dir)
            side = load_sidechannel(args.sidechannel)
            if side is not None and args.sidechannel:
                side["_path"] = str(args.sidechannel)
            extra = score_mkv(net, gt, args.mkv, device, side=side)
            print("package scorer:", extra)
        stage_package(args.work_dir, args.name, args.mkv, args.sidechannel, extra_rec=extra)


if __name__ == "__main__":
    main()
