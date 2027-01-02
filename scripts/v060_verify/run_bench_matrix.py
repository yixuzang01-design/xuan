#!/usr/bin/env python3
"""Step 4 Gate 3: 210.0W 6-benchmark production verification matrix for v0.6.0."""
from __future__ import annotations

import argparse
import http.client
import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_util import (
    H3_CLI,
    H3_SERVER,
    REPO,
    decode_image_rgb,
    parse_manifest,
    probe_mp4_bt709,
    read_kfd_pids,
    read_power_cap_uw,
    run_gpu_locked,
)

WORK = REPO / "build" / "v060_bench_matrix"
RESULTS_PATH = WORK / "bench_results.json"

CASE3_PROMPT = (
    "A lone Ming dynasty general in ornate dark iron armor stands on a windswept "
    "coastal cliff overlooking a burning fleet at dusk, dramatic golden sunset "
    "lighting, billowing crimson war banners, crashing waves, cinematic 35mm film, "
    "ultra detailed."
)
S20R23_WORKFLOW = Path(
    "/home/xblerw/ComfyUI/projects/多人打斗方案研究_20261205/workflows/"
    "S20R23_CN_SNAPPY_E040_2P_s7788.json"
)
S20R23_REFS = [
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_0_明军水兵_正面.png",
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_1_日军足轻_正面.png",
    "/home/xblerw/ComfyUI/input/r2v_S20R12_2P_FIERCE_v2_s3266_2_日军_安宅船_右舷.png",
]
S20R23_DEPTH = "/home/xblerw/ComfyUI/input/s20_depth_humanoid_2p_snappy_orbit.mp4"
CN_FILE = "/home/xblerw/ComfyUI/models/model_patches/MiniMax-H3-Fun-Controlnet-Union-2.0-comfy.safetensors"
P2_TURBO = "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0"
IMG_REFS = [
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_正面.png",
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_侧面.png",
    "/home/xblerw/ComfyUI/assets/人物/岛津义弘_正面.png",
]


def load_s20_prompt() -> str:
    return json.loads(S20R23_WORKFLOW.read_text(encoding="utf-8"))["r2v"]["inputs"]["prompt"]


def summarize_video_run(name: str, args: list[str], out_mp4: Path, timeout: int = 2400) -> dict:
    import re
    pcap = read_power_cap_uw()
    log = WORK / "logs" / f"{name}.log"
    rc, dt, out = run_gpu_locked([str(H3_CLI)] + args + ["--out", str(out_mp4)], timeout=timeout, log_path=log)
    man = parse_manifest(out_mp4) if out_mp4.exists() else {}
    bt = probe_mp4_bt709(out_mp4) if out_mp4.exists() else {"bt709_ok": False}
    stages = {
        s.get("stage_id", s.get("stage", "?")): round(float(s.get("elapsed_ms", 0.0)) / 1000.0, 2)
        for s in man.get("stages", [])
    }
    for k in ("A", "B1", "C", "B2", "D"):
        m = re.search(rf"\b{k}=([0-9]+(?:\.[0-9]+)?)ms\b", out)
        if m:
            stages[k] = round(float(m.group(1)) / 1000.0, 2)
    pf_total = int(man.get("total_pf_delta", sum(int(s.get("pf_delta", 0)) for s in man.get("stages", []))))
    vmm_post = int(man.get("max_vmm_post_free_mib", max([int(s.get("vmm_post_free_mib", 0)) for s in man.get("stages", [])] or [0])))
    m_swap = re.search(r"swap:\s*([0-9.]+[A-Za-z]*)", out)
    swap_str = m_swap.group(1) if m_swap else "0B"
    swap_zero = swap_str in ("0B", "0", "0.0B")
    peak_mib = man.get("max_peak_vram_mib", man.get("card_peak_mib"))
    ok = (
        rc == 0 and pcap == 210000000 and bt.get("bt709_ok", False)
        and pf_total == 0 and vmm_post == 0 and swap_zero
        and bool(man.get("passed", False))
        and bool(man.get("frame_qa", {}).get("passed", True))
    )
    res = {
        "ok": ok, "rc": rc, "wall_s": round(dt, 2), "power1_cap_uw": pcap,
        "stages_s": stages, "card_peak_mib": peak_mib,
        "pf_delta": pf_total, "vmm_post_free_mib": vmm_post, "swap": swap_str,
        "bt709_ok": bt.get("bt709_ok", False), "nb_frames": bt.get("nb_frames"),
        "kfd_pids_after": read_kfd_pids(),
    }
    print(f"[BENCH] {name}: ok={ok} wall={dt:.2f}s stages={stages} peak={peak_mib}MiB swap={swap_str}", flush=True)
    return res


def bench_case3_track_a() -> dict:
    return summarize_video_run("case3_track_a", [
        "--mode", "t2va", "--twopass", "--prompt", CASE3_PROMPT,
        "--width", "960", "--height", "544", "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "243", "--steps", "20", "--dense-steps", "4", "--solver", "euler",
        "--pass2-steps", "4", "--pass2-dense-steps", "0", "--pass2-denoise", "0.50", "--pass2-lora", P2_TURBO,
        "--cfg", "1.0", "--pass2-cfg", "1.0", "--seed", "20261220", "--pass2-seed", "20261220",
        "--spark-topk", "0.20", "--video-vae-mode", "int8",
    ], WORK / "case3_track_a.mp4")


def bench_case3_fast_master() -> dict:
    return summarize_video_run("case3_fast_master", [
        "--mode", "t2va", "--twopass", "--prompt", CASE3_PROMPT,
        "--width", "960", "--height", "544", "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "243", "--fast-master", "1", "--pass2-dense-steps", "0", "--pass2-denoise", "0.50",
        "--pass2-lora", P2_TURBO, "--cfg", "1.0", "--pass2-cfg", "1.0",
        "--seed", "20261220", "--pass2-seed", "20261220", "--video-vae-mode", "int8",
    ], WORK / "case3_fast_master.mp4")


def bench_case4_362f() -> dict:
    return summarize_video_run("case4_362f", [
        "--mode", "t2va", "--twopass", "--prompt", CASE3_PROMPT,
        "--width", "960", "--height", "544", "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "362", "--steps", "20", "--dense-steps", "4", "--solver", "euler",
        "--pass2-steps", "4", "--pass2-dense-steps", "0", "--pass2-denoise", "0.50", "--pass2-lora", P2_TURBO,
        "--cfg", "1.0", "--pass2-cfg", "1.0", "--seed", "20261220", "--pass2-seed", "20261220",
        "--spark-topk", "0.20", "--video-vae-mode", "int8",
    ], WORK / "case4_362f.mp4", timeout=2400)


def bench_481f_longtake() -> dict:
    return summarize_video_run("longtake_481f", [
        "--mode", "t2va", "--twopass", "--prompt", CASE3_PROMPT,
        "--width", "960", "--height", "544", "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "481", "--steps", "14", "--dense-steps", "2", "--solver", "unipc",
        "--pass2-steps", "3", "--pass2-dense-steps", "0", "--pass2-denoise", "0.50", "--pass2-lora", P2_TURBO,
        "--cfg", "1.0", "--pass2-cfg", "1.0", "--seed", "20261220", "--pass2-seed", "20261220",
        "--spark-topk", "0.20", "--video-vae-mode", "int8",
    ], WORK / "longtake_481f.mp4", timeout=2400)


def bench_s20r23_p2cn() -> dict:
    prompt = load_s20_prompt()
    lat = WORK / "s20r23_p2cn_b1.latent.safetensors"
    args1 = [
        "--mode", "ref2va", "--twopass", "--prompt", prompt,
        "--width", "960", "--height", "544", "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "124", "--steps", "14", "--dense-steps", "2", "--solver", "unipc",
        "--pass2-steps", "3", "--pass2-dense-steps", "0", "--pass2-denoise", "0.65", "--pass2-lora", P2_TURBO,
        "--cfg", "1.0", "--pass2-cfg", "1.0", "--seed", "7788", "--pass2-seed", "7789",
        "--shift-v", "12.0", "--shift-a", "3.0", "--spark-topk", "0.20",
        "--video-vae-mode", "int8", "--ref-image-size", "match",
        "--lora", "H3_Combat_V2.safetensors:0.7", "--lora", "Motion_Repair_V2.safetensors:0.5",
        "--controlnet", CN_FILE, "--control-video", S20R23_DEPTH,
        "--control-mode", "depth", "--control-strength", "0.70",
        "--control-start", "0.0", "--control-end", "0.40",
        "--pass2-controlnet", "1", "--pass2-control-strength", "0.60",
        "--pass2-control-start", "0.0", "--pass2-control-end", "0.85",
        "--save-latent", str(lat),
    ]
    for r in S20R23_REFS:
        args1.extend(["--ref-image", r])
    r1 = summarize_video_run("s20r23_p2cn_full", args1, WORK / "s20r23_p2cn_full.mp4")
    args2 = [
        "--mode", "ref2va", "--prompt", prompt,
        "--from-latent", str(lat), "--pass2-width", "1920", "--pass2-height", "1088",
        "--frames", "124", "--pass2-steps", "3", "--pass2-dense-steps", "0", "--pass2-denoise", "0.65",
        "--pass2-cfg", "1.0", "--pass2-seed", "7789", "--pass2-lora", P2_TURBO,
        "--solver", "unipc", "--spark-topk", "0.20", "--video-vae-mode", "int8",
        "--pass2-controlnet", "1", "--controlnet", CN_FILE, "--control-video", S20R23_DEPTH,
        "--control-mode", "depth", "--pass2-control-strength", "0.60",
        "--pass2-control-start", "0.0", "--pass2-control-end", "0.85",
    ]
    r2 = summarize_video_run("s20r23_p2cn_resume", args2, WORK / "s20r23_p2cn_resume.mp4")
    return {"full": r1, "from_latent_resume": r2, "ok": r1["ok"] and r2["ok"]}


def bench6_resident_server() -> dict:
    """Bench 6: h3_server --resident-dit full hot-path + 3-ref 2K + inpaint MAE==0 + video<->image swap."""
    # Run self-contained driver script inside a single r9700_gpu_lock.sh invocation
    driver = WORK / "bench6_driver.py"
    driver.write_text(BENCH6_DRIVER_SRC, encoding="utf-8")
    out_json = WORK / "bench6_result.json"
    rc, dt, _ = run_gpu_locked(
        ["python3", str(driver), str(WORK / "bench6_run"), str(out_json)],
        timeout=1800,
        log_path=WORK / "logs" / "bench6.log",
    )
    res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {"ok": False, "rc": rc}
    res["wall_s"] = round(dt, 2)
    res["kfd_pids_after"] = read_kfd_pids()
    res["ok"] = bool(res.get("ok")) and rc == 0 and len(res["kfd_pids_after"]) == 0
    print(f"[BENCH] bench6: ok={res['ok']} wall={dt:.2f}s", flush=True)
    return res


BENCH6_DRIVER_SRC = r'''#!/usr/bin/env python3
import http.client, json, signal, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/xblerw/r9700-h3-engine/scripts/v060_verify")
from metrics_util import H3_SERVER, decode_image_rgb, probe_mp4_bt709, read_power_cap_uw

REFS = [
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_正面.png",
    "/home/xblerw/ComfyUI/assets/人物/邓子龙_侧面.png",
    "/home/xblerw/ComfyUI/assets/人物/岛津义弘_正面.png",
]

def wait_health(port, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200: return
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError("server unhealthy")

def post(port, payload, timeout=600.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/h3/render", body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read().decode("utf-8", errors="replace")
    conn.close()
    return r.status, json.loads(data) if data.startswith("{") else {"raw": data}

work = Path(sys.argv[1]); out_json = Path(sys.argv[2])
in_dir = work / "in"; out_dir = work / "out"
in_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
ref_copies = []
for i, src in enumerate(REFS):
    dst = in_dir / f"ref_{i}.png"; dst.write_bytes(Path(src).read_bytes()); ref_copies.append(str(dst))
canvas = in_dir / "canvas.png"; mask = in_dir / "mask.png"
subprocess.run(["ffmpeg","-y","-i",ref_copies[0],"-vf","scale=1920:1088:force_original_aspect_ratio=increase,crop=1920:1088","-frames:v","1",str(canvas)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(["ffmpeg","-y","-f","lavfi","-i","color=c=black:s=1920x1088:d=1","-vf","drawbox=x=704:y=288:w=512:h=512:color=white:t=fill","-frames:v","1",str(mask)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

port = 18962
srv_log = work / "server.log"
log_f = open(srv_log, "w", encoding="utf-8")
proc = subprocess.Popen([str(H3_SERVER),"--host","127.0.0.1","--port",str(port),"--resident-dit","--out-dir",str(out_dir),"--input-dir",str(in_dir)], stdout=log_f, stderr=subprocess.STDOUT)
res = {"power1_cap_uw": read_power_cap_uw(), "steps": {}}
try:
    wait_health(port)
    nonce = int(time.time())
    p_img = f"Ming dynasty admiral portrait in ornate bronze armor, dramatic dusk light, sharp detail, b6_{nonce}"
    # 1. Cold 1088p 6-step PDD
    t0 = time.monotonic()
    s1, d1 = post(port, {"mode":"h3_image","prompt":p_img,"width":1920,"height":1088,"steps":6,"cfg":1.0,"seed":101,"out_path":str(out_dir/"1_cold.png")})
    res["steps"]["cold_1088p"] = {"http":s1, "wall_s":round(time.monotonic()-t0, 3), "ok":s1==200}
    # 2. Warm resident 1088p (same prompt -> cache hit + resident DiT + co-resident H3ImageVAE)
    t0 = time.monotonic()
    s2, d2 = post(port, {"mode":"h3_image","prompt":p_img,"width":1920,"height":1088,"steps":6,"cfg":1.0,"seed":102,"out_path":str(out_dir/"2_warm_a.png")})
    w2 = time.monotonic() - t0
    t0 = time.monotonic()
    s2b, d2b = post(port, {"mode":"h3_image","prompt":p_img,"width":1920,"height":1088,"steps":6,"cfg":1.0,"seed":103,"out_path":str(out_dir/"2_warm_b.png")})
    w2b = time.monotonic() - t0
    res["steps"]["warm_1088p_a"] = {"http":s2, "wall_s":round(w2, 3), "ok":s2==200 and w2 < 5.0}
    res["steps"]["warm_1088p_b"] = {"http":s2b, "wall_s":round(w2b, 3), "ok":s2b==200 and w2b < 5.0}
    # 3. 3-Ref 2K (2048x1152)
    t0 = time.monotonic()
    s3, d3 = post(port, {"mode":"h3_image","prompt":f"Ming admiral and samurai standoff, b6_3ref_{nonce}","width":2048,"height":1152,"steps":6,"cfg":1.0,"seed":201,"ref_images":ref_copies,"out_path":str(out_dir/"3_3ref_2k.png")})
    res["steps"]["3ref_2k"] = {"http":s3, "wall_s":round(time.monotonic()-t0, 3), "ok":s3==200}
    # 4. Inpaint 1088p after prompt-cache miss + protected MAE==0
    inp_out = out_dir / "4_inpaint.png"
    t0 = time.monotonic()
    s4, d4 = post(port, {"mode":"h3_image","prompt":f"Golden dragon breastplate armor relief, b6_inp_{nonce}","width":1920,"height":1088,"steps":6,"cfg":1.0,"seed":301,"denoise":1.0,"canvas_path":str(canvas),"mask_path":str(mask),"mask_feather_px":8,"out_path":str(inp_out)})
    prot_mae = -1.0
    if s4 == 200 and inp_out.exists():
        c_rgb = decode_image_rgb(canvas); m_rgb = decode_image_rgb(mask)[...,0]; o_rgb = decode_image_rgb(inp_out)
        # Strictly outside feathered region (border > 24px from white box [704..1216, 288..800])
        prot = np.ones((1088, 1920), dtype=bool)
        prot[256:832, 672:1248] = False
        prot_mae = float(np.mean(np.abs(c_rgb[prot].astype(np.float32) - o_rgb[prot].astype(np.float32))))
    res["steps"]["inpaint_1088p"] = {"http":s4, "wall_s":round(time.monotonic()-t0, 3), "protected_mae":prot_mae, "ok":s4==200 and prot_mae == 0.0}
    # 5. Image -> Video hot switch (544p 39f 8-step)
    vid_out = out_dir / "5_video_switch.mp4"
    t0 = time.monotonic()
    s5, d5 = post(port, {"mode":"t2va","prompt":f"Ocean waves hitting Ming ship bow at sunset, b6_vid_{nonce}","width":960,"height":544,"frames":39,"steps":8,"dense_steps":2,"solver":"unipc","cfg":1.0,"seed":401,"video_vae_mode":"int8","out_path":str(vid_out)})
    bt5 = probe_mp4_bt709(vid_out) if (s5==200 and vid_out.exists()) else {"bt709_ok":False}
    res["steps"]["img_to_video"] = {"http":s5, "wall_s":round(time.monotonic()-t0, 3), "bt709_ok":bt5.get("bt709_ok"), "ok":s5==200 and bt5.get("bt709_ok",False)}
    # 6. Video -> Image hot switch back
    t0 = time.monotonic()
    s6, d6 = post(port, {"mode":"h3_image","prompt":p_img,"width":1920,"height":1088,"steps":6,"cfg":1.0,"seed":104,"out_path":str(out_dir/"6_video_to_img.png")})
    res["steps"]["video_to_img"] = {"http":s6, "wall_s":round(time.monotonic()-t0, 3), "ok":s6==200}
    res["ok"] = (res["power1_cap_uw"] == 210000000) and all(v["ok"] for v in res["steps"].values())
finally:
    proc.send_signal(signal.SIGTERM)
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    log_f.close()
out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2), flush=True)
sys.exit(0 if res.get("ok") else 1)
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="Comma list: bench6,s20r23,case3_a,case3_fm,case4,481f")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    runners = [
        ("bench6", bench6_resident_server),
        ("s20r23", bench_s20r23_p2cn),
        ("case3_a", bench_case3_track_a),
        ("case3_fm", bench_case3_fast_master),
        ("case4", bench_case4_362f),
        ("481f", bench_481f_longtake),
    ]
    wanted = None if args.only == "all" else {x.strip().lower() for x in args.only.split(",")}
    all_ok = True
    for k, fn in runners:
        if wanted is not None and k not in wanted:
            continue
        print(f"\n================ BENCH {k.upper()} ================", flush=True)
        r = fn()
        results[k] = r
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        if not r.get("ok"):
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
