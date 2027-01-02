#!/usr/bin/env python3
"""Minimal GPU repro for Step 1: h3_server --resident-dit 3-ref 2K -> prompt-miss img_inpaint_1088p."""
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path("/home/xblerw/r9700-h3-engine")
SERVER_BIN = REPO / "build_lto" / "h3_server"
REFS = [
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_正面.png",
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_侧面.png",
    "/home/xblerw/ComfyUI/assets/人物/岛津义弘_正面.png",
]


def wait_health(port: int, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError("h3_server failed to become healthy")


def post_json(port: int, path: str, payload: dict, timeout: float = 600.0):
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, data


def make_mask_png(path: Path, w: int = 1920, h: int = 1088) -> None:
    # Pure black mask with white center box (512x512) using ffmpeg
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d=1",
        "-vf", f"drawbox=x={(w-512)//2}:y={(h-512)//2}:w=512:h=512:color=white:t=fill",
        "-frames:v", "1", str(path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    port = 18961
    work = Path(tempfile.mkdtemp(prefix="v060_repro_inpaint_", dir=str(REPO / "build")))
    out_dir = work / "out"
    in_dir = work / "in"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir.mkdir(parents=True, exist_ok=True)

    # Copy 3 refs + canvas + mask into in_dir so server input_dir sandbox accepts them
    ref_copies = []
    for idx, src in enumerate(REFS):
        dst = in_dir / f"ref_{idx}.png"
        dst.write_bytes(Path(src).read_bytes())
        ref_copies.append(str(dst))
    canvas = in_dir / "canvas_1088p.png"
    subprocess.run([
        "ffmpeg", "-y", "-i", ref_copies[0],
        "-vf", "scale=1920:1088:force_original_aspect_ratio=increase,crop=1920:1088",
        "-frames:v", "1", str(canvas),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mask = in_dir / "mask_1088p.png"
    make_mask_png(mask, 1920, 1088)

    srv_log = work / "server.log"
    cmd = [
        str(SERVER_BIN),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--resident-dit",
        "--out-dir", str(out_dir),
        "--input-dir", str(in_dir),
    ]
    print(f"[repro] launching: {' '.join(cmd)}", flush=True)
    log_f = open(srv_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        wait_health(port)
        nonce = int(time.time())
        # Req 1: 3-ref 2K H3-Image
        req1 = {
            "mode": "h3_image",
            "prompt": f"Cinematic historical Ming dynasty navy admiral portrait, sharp detail, nonce_{nonce}_a",
            "width": 2048,
            "height": 1152,
            "steps": 6,
            "cfg": 1.0,
            "seed": 42,
            "ref_images": ref_copies,
            "out_path": str(out_dir / "req1_3ref_2k.png"),
        }
        t0 = time.time()
        st1, body1 = post_json(port, "/v1/h3/render", req1)
        print(f"[repro] Req1 (3-ref 2K): HTTP {st1} in {time.time()-t0:.2f}s", flush=True)
        print(f"[repro] Req1 body: {body1[:500]}", flush=True)
        if st1 != 200:
            return 2

        # Req 2: img_inpaint_1088p with prompt cache MISS
        req2 = {
            "mode": "h3_image",
            "prompt": f"Ornate golden bronze armor breastplate with dragon relief, studio lighting, nonce_{nonce}_b",
            "width": 1920,
            "height": 1088,
            "steps": 6,
            "cfg": 1.0,
            "seed": 43,
            "denoise": 1.0,
            "canvas_path": str(canvas),
            "mask_path": str(mask),
            "mask_feather_px": 8,
            "out_path": str(out_dir / "req2_inpaint_1088p.png"),
        }
        t1 = time.time()
        st2, body2 = post_json(port, "/v1/h3/render", req2)
        print(f"[repro] Req2 (inpaint 1088p): HTTP {st2} in {time.time()-t1:.2f}s", flush=True)
        print(f"[repro] Req2 body: {body2[:800]}", flush=True)
        return 0 if st2 == 200 else 1
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()
        print("=== SERVER LOG TAIL ===", flush=True)
        lines = srv_log.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines[-80:]:
            print(ln, flush=True)


if __name__ == "__main__":
    sys.exit(main())
