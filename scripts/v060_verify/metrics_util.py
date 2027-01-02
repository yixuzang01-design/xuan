#!/usr/bin/env python3
"""Shared metrics & GPU-locked runner utilities for v0.6.0 verification."""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path("/home/xblerw/r9700-h3-engine")
GPU_LOCK = REPO / "scripts" / "r9700_gpu_lock.sh"
BUILD_LTO = REPO / "build_lto"
H3_CLI = BUILD_LTO / "h3_cli"
H3_SERVER = BUILD_LTO / "h3_server"


def read_power_cap_uw() -> int:
    for p in Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/power1_cap"):
        try:
            return int(p.read_text().strip())
        except Exception:
            pass
    return -1


def read_kfd_pids() -> list[str]:
    r = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True)
    return [x for x in r.stdout.split() if x.isdigit()]


def run_gpu_locked(
    cmd: list[str],
    timeout: int = 1800,
    log_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, float, str]:
    full = [
        str(GPU_LOCK),
        "--systemd",
        "--timeout",
        str(timeout),
        "--",
        "env",
        "HIP_VISIBLE_DEVICES=0",
        "ROCR_VISIBLE_DEVICES=0",
        "CUDA_VISIBLE_DEVICES=",
    ]
    if extra_env:
        for k, v in extra_env.items():
            full.append(f"{k}={v}")
    full.extend(cmd)
    t0 = time.monotonic()
    proc = subprocess.run(
        full,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=timeout + 120,
    )
    dt = time.monotonic() - t0
    out = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out, encoding="utf-8", errors="replace")
    return proc.returncode, dt, out


def decode_video_rgb(path: Path, max_frames: int = 0) -> np.ndarray:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,nb_frames",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24"]
    if max_frames > 0:
        cmd.extend(["-vframes", str(max_frames)])
    cmd.append("-")
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = w * h * 3
    nf = len(raw) // frame_bytes
    return np.frombuffer(raw[: nf * frame_bytes], dtype=np.uint8).reshape(nf, h, w, 3)


def decode_image_rgb(path: Path) -> np.ndarray:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw[: w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def probe_mp4_bt709(path: Path) -> dict[str, Any]:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,nb_frames,r_frame_rate",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    st = json.loads(r.stdout)["streams"][0]
    ok = (
        st.get("pix_fmt") == "yuv420p"
        and st.get("color_range") == "tv"
        and st.get("color_space") == "bt709"
        and st.get("color_transfer") == "bt709"
        and st.get("color_primaries") == "bt709"
    )
    st["bt709_ok"] = ok
    return st


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.shape[0], b.shape[0]) if a.ndim == 4 else None
    if n is not None:
        a, b = a[:n], b[:n]
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def cos_sim_u8(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    n = min(fa.size, fb.size)
    fa, fb = fa[:n], fb[:n]
    denom = math.sqrt(float(np.dot(fa, fa)) * float(np.dot(fb, fb))) + 1e-12
    return float(np.dot(fa, fb)) / denom


def laplacian_var(frames: np.ndarray) -> float:
    # 2D 4-neighbor Laplacian variance on luma
    y = (
        0.2126 * frames[..., 0].astype(np.float32)
        + 0.7152 * frames[..., 1].astype(np.float32)
        + 0.0722 * frames[..., 2].astype(np.float32)
    )
    lap = (
        y[:, :-2, 1:-1] + y[:, 2:, 1:-1] + y[:, 1:-1, :-2] + y[:, 1:-1, 2:]
        - 4.0 * y[:, 1:-1, 1:-1]
    )
    return float(np.var(lap))


def sobel_corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.shape[0], b.shape[0])
    def grad_mag(f: np.ndarray) -> np.ndarray:
        y = (
            0.2126 * f[..., 0].astype(np.float32)
            + 0.7152 * f[..., 1].astype(np.float32)
            + 0.0722 * f[..., 2].astype(np.float32)
        )
        gx = (
            -y[:, :-2, :-2] + y[:, :-2, 2:]
            - 2.0 * y[:, 1:-1, :-2] + 2.0 * y[:, 1:-1, 2:]
            - y[:, 2:, :-2] + y[:, 2:, 2:]
        )
        gy = (
            -y[:, :-2, :-2] - 2.0 * y[:, :-2, 1:-1] - y[:, :-2, 2:]
            + y[:, 2:, :-2] + 2.0 * y[:, 2:, 1:-1] + y[:, 2:, 2:]
        )
        return np.sqrt(gx * gx + gy * gy + 1e-8).ravel()
    ga = grad_mag(a[:n])
    gb = grad_mag(b[:n])
    ga = ga - ga.mean()
    gb = gb - gb.mean()
    denom = math.sqrt(float(np.dot(ga, ga)) * float(np.dot(gb, gb))) + 1e-12
    return float(np.dot(ga, gb)) / denom


def saturated_pixel_ratio(frames: np.ndarray) -> float:
    return float(np.mean((frames >= 254) | (frames <= 1)))


def seam_spike_ratio(frames: np.ndarray, seam_frames: list[int], radius: int = 8) -> float:
    if frames.shape[0] < 4:
        return 1.0
    diffs = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=(1, 2, 3))
    med = float(np.median(diffs)) + 1e-6
    peak = 0.0
    for sf in seam_frames:
        lo = max(0, sf - radius)
        hi = min(len(diffs), sf + radius + 1)
        if hi > lo:
            peak = max(peak, float(np.max(diffs[lo:hi])))
    return peak / med


def odd_even_osc_ratio(frames: np.ndarray) -> float:
    if frames.shape[0] < 6:
        return 1.0
    diffs = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=(1, 2, 3))
    even = float(np.mean(diffs[0::2])) + 1e-6
    odd = float(np.mean(diffs[1::2])) + 1e-6
    return max(even / odd, odd / even)


def parse_manifest(mp4_path: Path) -> dict[str, Any]:
    cand = Path(str(mp4_path) + ".manifest.json")
    if cand.exists():
        return json.loads(cand.read_text(encoding="utf-8"))
    cand2 = mp4_path.with_suffix(".manifest.json")
    if cand2.exists():
        return json.loads(cand2.read_text(encoding="utf-8"))
    return {}
